"""Real-time fraud scoring with XGBoost, the TabularResNet (ONNX) and their blend.

Uses persisted cleaning, feature, scaling, and calibration artifacts for serving.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
import xgboost as xgb

from src.features.history import amount_ratio, cap_device_age
from src.models.blend_shap import Explanation, group_columns, log_odds, shapley_values
from src.models.metrics_and_cost import apply_calibrator

DEVICE_HISTORY = ("dev_hist_tx_count", "dev_hist_amount_mean", "dev_tx_prev_step")
ACCOUNT_HISTORY = ("prior_tx_count_24h", "time_since_last_tx_hours")
# Newer history fields. Older callers may leave them out.
EXTRA_HISTORY = ("prior_tx_count_1h", "device_age_hours", "cust_hist_tx_count", "cust_hist_amount_mean",
                 "dev_other_customers")
SHAP_REFERENCE = "shap_reference.npz"
# Request field shown next to each signal group in the explanation
GROUP_FIELD = {
    "balance": "oldbalanceOrg", "device": "is_new_device", "device_ship": "is_new_device",
    "age": "account_age_days", "ip_young": "account_age_days", "geo_ip": "ip_country",
    "geo_ship": "shipping_country", "failed": "failed_payment_attempts_24h",
    "velocity": "prior_tx_count_24h", "customer": "cust_hist_amount_mean", "hour": "tx_hour_of_day", "dest": "oldbalanceDest",
}


def has_velocity_history(record: Dict[str, Any]) -> bool:
    """Return whether both account and device history were supplied."""
    return all(pd.notna(record.get(col)) for col in ACCOUNT_HISTORY + DEVICE_HISTORY)


class FraudPredictor:
    """Loads persisted artifacts and scores single or batch pre-authorization transactions."""

    def __init__(self, artifacts_dir: str = "artifacts") -> None:
        self.art_dir = Path(artifacts_dir)
        self.imputers = json.loads((self.art_dir / "cleaning_imputers.json").read_text(encoding="utf-8"))
        self.feature_spec = json.loads((self.art_dir / "feature_spec.json").read_text(encoding="utf-8"))
        self.thresholds = json.loads((self.art_dir / "thresholds.json").read_text(encoding="utf-8"))
        self.selection_meta = json.loads(
            (self.art_dir / "model_selection_metadata.json").read_text(encoding="utf-8")
        )

        self.dl_scaler = joblib.load(self.art_dir / "dl_scaler.joblib")
        self.calibrators = joblib.load(self.art_dir / "calibrators.joblib")

        # Use the portable trained model instead of the version-bound Python pickle.
        self.xgb_model = xgb.XGBClassifier(device="cpu")
        self.xgb_model.load_model(self.art_dir / "xgb.ubj")
        self.xgb_booster = self.xgb_model.get_booster()

        self.onnx_session = ort.InferenceSession(
            str(self.art_dir / "tabular_resnet.onnx"),
            providers=["CPUExecutionProvider"],
        )

        self.numeric_cols: List[str] = self.feature_spec["numeric_cols"]
        self.log1p_set = set(self.feature_spec["log1p_cols"])
        self.categorical_cols: List[str] = self.feature_spec["categorical_cols"]
        self.vocabs: Dict[str, Dict[str, int]] = self.feature_spec["categorical_vocabs"]
        self.all_feature_cols: List[str] = self.numeric_cols + self.categorical_cols
        self.train_p99_amount = float(self.feature_spec["train_p99_amount_cutoff"])

        # Train medians on the original scale. History that the caller does not have takes these values.
        center = np.asarray(self.dl_scaler.center_, dtype=np.float64)
        self.train_medians = {
            col: float(np.expm1(value) if col in self.log1p_set else value)
            for col, value in zip(self.numeric_cols, center)
        }
        med = self.imputers["numeric_medians_fit_on_train"]
        self.age_median = float(med["account_age_days"])
        self.dist_median = float(med["ip_to_billing_distance_km"])

        blend_w = self.selection_meta["blend_weights"]
        self.w_xgb = float(blend_w["xgb"])
        self.w_dl = float(blend_w["dl_tabular_resnet_focal"])

        # Blend explanations: one flat row holds tree inputs, then network inputs.
        self.best_trees = (0, int(self.xgb_booster.best_iteration) + 1)
        n_num, n_all = len(self.numeric_cols), len(self.all_feature_cols)
        self.flat_groups = {
            name: np.concatenate([cols, cols + n_all])
            for name, cols in group_columns(self.all_feature_cols).items()
        }
        self._flat_split = (n_all, n_all + n_num)
        with np.load(self.art_dir / SHAP_REFERENCE, allow_pickle=False) as stored:
            self.shap_reference = stored["rows"]

    def prepare_feature_matrices(
        self, records: List[Dict[str, Any]] | pd.DataFrame
    ) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """Apply Module 3 cleaning & Module 4 causal feature transforms to raw dicts."""
        df = pd.DataFrame(records).copy()

        # Ensure optional fields exist cleanly
        defaults = {
            "account_age_days": np.nan,
            "browser_family": None,
            "channel": "mobile_app",
            "ip_country": None,
            "ip_to_billing_distance_km": np.nan,
            **dict.fromkeys(DEVICE_HISTORY + ACCOUNT_HISTORY + EXTRA_HISTORY, np.nan),
            "failed_payment_attempts_24h": 0.0,
            "dest_hist_tx_count": 0.0,
            "dest_hist_amount_mean": 0.0,
            "nameDest": "",
        }
        for col, dflt in defaults.items():
            if col not in df.columns:
                df[col] = dflt

        # Module 3 cleaning parity
        df["channel"] = df["channel"].fillna("mobile_app").astype(str).str.strip().str.lower()

        raw_age = pd.to_numeric(df["account_age_days"], errors="coerce")
        raw_dist = pd.to_numeric(df["ip_to_billing_distance_km"], errors="coerce")
        ip_c_str = df["ip_country"].where(df["ip_country"].notna(), "Unknown").astype(str)
        br_str = df["browser_family"].where(df["browser_family"].notna(), "Unknown").astype(str)

        df["is_missing_geoip"] = (
            (ip_c_str == "Unknown") | raw_dist.isna() | (raw_dist < 0)
        ).astype(np.int8)
        df["is_missing_browser"] = (br_str == "Unknown").astype(np.int8)
        df["is_missing_age_sentinel"] = (raw_age.isna() | (raw_age < 0)).astype(np.int8)

        raw_age = raw_age.mask(raw_age < 0, np.nan).fillna(self.age_median).astype(np.float32)
        raw_dist = raw_dist.mask(raw_dist < 0, np.nan).fillna(self.dist_median).astype(np.float32)

        df["account_age_days"] = raw_age
        df["ip_to_billing_distance_km"] = raw_dist
        df["ip_country"] = ip_c_str
        df["browser_family"] = br_str

        # Module 4 causal & derived feature parity
        amt = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        old_org = pd.to_numeric(df["oldbalanceOrg"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        old_dest = pd.to_numeric(df["oldbalanceDest"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

        df["amount"] = amt.astype(np.float32)
        df["oldbalanceOrg"] = old_org.astype(np.float32)
        df["oldbalanceDest"] = old_dest.astype(np.float32)

        dev_hist_cnt = pd.to_numeric(df["dev_hist_tx_count"], errors="coerce").to_numpy(dtype=np.float32)
        dev_hist_mean = pd.to_numeric(df["dev_hist_amount_mean"], errors="coerce").to_numpy(dtype=np.float32)
        dev_prev = pd.to_numeric(df["dev_tx_prev_step"], errors="coerce").to_numpy(dtype=np.float32)
        dest_hist_cnt = pd.to_numeric(df["dest_hist_tx_count"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        dest_hist_mean = pd.to_numeric(df["dest_hist_amount_mean"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)

        df["dev_hist_tx_count"] = dev_hist_cnt
        df["dev_hist_amount_mean"] = dev_hist_mean
        df["dev_tx_prev_step"] = dev_prev
        df["dev_amount_ratio_to_hist"] = amount_ratio(amt, dev_hist_mean, dev_hist_cnt)
        for col in EXTRA_HISTORY:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)
        df["device_age_hours"] = cap_device_age(df["device_age_hours"])
        df["cust_amount_ratio_to_hist"] = amount_ratio(amt, df["cust_hist_amount_mean"], df["cust_hist_tx_count"])

        df["dest_hist_tx_count"] = dest_hist_cnt
        df["dest_hist_amount_mean"] = dest_hist_mean
        df["dest_is_new_counterparty"] = (dest_hist_cnt == 0).astype(np.int8)
        df["is_merchant_dest"] = (
            df["nameDest"].fillna("").astype(str).str.startswith("M")
        ).astype(np.int8)

        df["is_zero_oldbalance_org"] = (old_org == 0.0).astype(np.int8)
        df["is_zero_oldbalance_dest"] = (old_dest == 0.0).astype(np.int8)
        df["is_zero_amount"] = (amt == 0.0).astype(np.int8)
        df["is_extreme_amount"] = (amt > self.train_p99_amount).astype(np.int8)
        df["is_high_risk_type"] = df["type"].isin(["TRANSFER", "CASH_OUT"]).astype(np.int8)

        ip_mm = (
            (df["ip_country"] != "Unknown")
            & (df["ip_country"].astype(str) != df["billing_country"].astype(str))
        ).astype(np.int8)
        df["ip_billing_mismatch"] = ip_mm
        df["shipping_country_mismatch"] = (
            df["shipping_country"].astype(str) != df["billing_country"].astype(str)
        ).astype(np.int8)
        df["is_new_device"] = pd.to_numeric(df["is_new_device"], errors="coerce").fillna(0).astype(np.int8)
        df["shipping_billing_mismatch"] = (
            pd.to_numeric(df["shipping_billing_mismatch"], errors="coerce").fillna(0).astype(np.int8)
        )
        df["new_device_x_shipping_mismatch"] = (
            df["is_new_device"].to_numpy() * df["shipping_billing_mismatch"].to_numpy()
        ).astype(np.int8)

        failed_att = pd.to_numeric(df["failed_payment_attempts_24h"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        prior_24h = pd.to_numeric(df["prior_tx_count_24h"], errors="coerce").to_numpy(dtype=np.float32)
        tsl = pd.to_numeric(df["time_since_last_tx_hours"], errors="coerce").to_numpy(dtype=np.float32)
        tx_hr = pd.to_numeric(df["tx_hour_of_day"], errors="coerce").fillna(12).to_numpy(dtype=np.int8)

        df["failed_payment_attempts_24h"] = failed_att
        df["prior_tx_count_24h"] = prior_24h
        df["time_since_last_tx_hours"] = tsl
        df["tx_hour_of_day"] = tx_hr
        df["is_night_tx"] = ((tx_hr >= 0) & (tx_hr <= 5)).astype(np.int8)
        # First transaction of the customer, 0 when unknown
        if "is_first_customer_tx" not in df.columns:
            df["is_first_customer_tx"] = 0
        df["is_first_customer_tx"] = (
            pd.to_numeric(df["is_first_customer_tx"], errors="coerce").fillna(0).astype(np.int8)
        )

        df["failed_attempts_x_log_amount"] = (failed_att * np.log1p(np.clip(amt, 0.0, None)).astype(np.float32)).astype(np.float32)
        df["ip_mismatch_div_account_age"] = (
            ip_mm.to_numpy(dtype=np.float32) / (raw_age.to_numpy(dtype=np.float32) + 1.0)
        ).astype(np.float32)
        df["velocity_burst_score"] = ((prior_24h + 1.0) / (tsl + 0.5)).astype(np.float32)
        hour_rad = 2.0 * np.pi * (tx_hr.astype(np.float32) / 24.0)
        df["hour_sin"] = np.sin(hour_rad).astype(np.float32)
        df["hour_cos"] = np.cos(hour_rad).astype(np.float32)

        # Build XGBoost Tree DataFrame + DL Continuous & Categorical Tensors
        # The models never saw missing values in training, so unknown history becomes the train median.
        X_tree = df[self.numeric_cols].fillna(self.train_medians)
        X_dl_cat = np.empty((len(df), len(self.categorical_cols)), dtype=np.int64)
        for j, col in enumerate(self.categorical_cols):
            vocab = self.vocabs[col]
            unk = len(vocab)
            idx_arr = df[col].astype(str).map(vocab).fillna(unk).astype(np.int32).to_numpy()
            X_dl_cat[:, j] = idx_arr.astype(np.int64)
            X_tree[col] = pd.Categorical(idx_arr, categories=list(range(unk + 1)))

        X_num = X_tree[self.numeric_cols].to_numpy(dtype=np.float32, copy=True)
        for j, col in enumerate(self.numeric_cols):
            if col in self.log1p_set:
                X_num[:, j] = np.log1p(np.clip(X_num[:, j], 0.0, None))
        X_dl_cont = np.clip(self.dl_scaler.transform(X_num).astype(np.float32), -10.0, 10.0)

        return X_tree, X_dl_cont, X_dl_cat

    def predict_batch_arrays(
        self, records: List[Dict[str, Any]] | pd.DataFrame
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], pd.DataFrame]:
        """Return calibrated & raw scores for all 3 serving models across a batch."""
        X_tree, X_dl_cont, X_dl_cat = self.prepare_feature_matrices(records)

        xgb_raw = self.xgb_model.predict_proba(X_tree)[:, 1].astype(np.float64)
        logits_dl = self.onnx_session.run(
            ["logits"], {"continuous": X_dl_cont, "categorical": X_dl_cat}
        )[0]
        dl_raw = 1.0 / (1.0 + np.exp(-np.clip(logits_dl.astype(np.float64), -40.0, 40.0)))

        xgb_cal = apply_calibrator(self.calibrators["xgb"], xgb_raw)
        dl_cal = apply_calibrator(self.calibrators["dl_tabular_resnet_focal"], dl_raw)
        blend_raw = self.w_xgb * xgb_cal + self.w_dl * dl_cal
        blend_cal = apply_calibrator(self.calibrators["gbdt_dl_blend"], blend_raw)

        raw_map = {
            "xgb": xgb_raw,
            "dl_tabular_resnet_focal": dl_raw,
            "gbdt_dl_blend": blend_raw,
        }
        cal_map = {
            "xgb": xgb_cal,
            "dl_tabular_resnet_focal": dl_cal,
            "gbdt_dl_blend": blend_cal,
        }
        return raw_map, cal_map, X_tree

    def flatten(self, X_tree: pd.DataFrame, X_dl_cont: np.ndarray, X_dl_cat: np.ndarray) -> np.ndarray:
        """Join the inputs of both branches into one row per transaction."""
        tree = np.column_stack([X_tree[c].astype(np.float32).to_numpy() for c in self.all_feature_cols])
        return np.concatenate([tree, X_dl_cont, X_dl_cat], axis=1).astype(np.float32)

    def flat_log_odds(self, rows: np.ndarray, model_name: str) -> np.ndarray:
        """Log-odds of a serving score for flattened rows. The blend is taken before its final calibrator."""
        n_tree, n_cont = self._flat_split
        prob = np.zeros(len(rows))
        if model_name != "dl_tabular_resnet_focal":
            matrix = xgb.DMatrix(rows[:, :n_tree], feature_names=self.xgb_booster.feature_names,
                                 feature_types=self.xgb_booster.feature_types, enable_categorical=True)
            raw = self.xgb_booster.predict(matrix, iteration_range=self.best_trees).astype(np.float64)
            prob = self.w_xgb * apply_calibrator(self.calibrators["xgb"], raw)
        logits = self.onnx_session.run(["logits"], {
            "continuous": rows[:, n_tree:n_cont], "categorical": rows[:, n_cont:].astype(np.int64),
        })[0]
        raw = 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float64), -40.0, 40.0)))
        calibrated = apply_calibrator(self.calibrators["dl_tabular_resnet_focal"], raw)
        return log_odds(calibrated if model_name == "dl_tabular_resnet_focal" else prob + self.w_dl * calibrated)

    def explain_score(self, row: np.ndarray, model_name: str = "gbdt_dl_blend") -> Explanation:
        """Shapley values of the network or blend score by signal group, for one flattened row."""
        return shapley_values(lambda rows: self.flat_log_odds(rows, model_name), row,
                              self.shap_reference, self.flat_groups)

    def explain_single(
        self, record: Dict[str, Any], model_name: str = "xgb", top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """Top-k risk factors of the model that made the decision.

        XGBoost alone uses exact TreeSHAP per feature. The network and the blend use sampled Shapley
        values per signal group, because TreeSHAP cannot read the network.
        """
        X_tree, X_dl_cont, X_dl_cat = self.prepare_feature_matrices([record])
        if model_name == "xgb":
            dmat = xgb.DMatrix(X_tree, enable_categorical=True)
            values = self.xgb_booster.predict(dmat, pred_contribs=True, iteration_range=self.best_trees)[0, :-1]
            names = fields = self.all_feature_cols
        else:
            explanation = self.explain_score(self.flatten(X_tree, X_dl_cont, X_dl_cat)[0], model_name)
            names, values = explanation.groups, explanation.values
            fields = [GROUP_FIELD.get(name, name) for name in names]

        factors: List[Dict[str, Any]] = []
        for idx in np.argsort(-np.abs(values))[:top_k]:
            field, value = fields[int(idx)], float(values[int(idx)])
            raw_val = record.get(field)
            if raw_val is None:
                raw_val = X_tree[field].iloc[0] if field in self.numeric_cols else "Unknown"
            factors.append({
                "feature": names[int(idx)],
                "shap_value": round(value, 4),
                "direction": "increases_risk" if value >= 0 else "decreases_risk",
                "feature_value": f"{raw_val:,.2f}" if isinstance(raw_val, (float, np.floating)) else str(raw_val),
            })
        return factors

    def predict_single(
        self,
        record: Dict[str, Any],
        model_name: str = "xgb",
        tau_review: Optional[float] = None,
        tau_block: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Score one transaction end-to-end with multi-model scores, decision, and SHAP factors."""
        t0 = time.perf_counter()
        raw_map, cal_map, _ = self.predict_batch_arrays([record])

        default_thr = self.thresholds[model_name]
        t_rev = float(default_thr["tau_review"] if tau_review is None else tau_review)
        t_blk = float(default_thr["tau_block"] if tau_block is None else tau_block)
        if t_rev > t_blk:
            t_rev = t_blk

        cal_p = float(cal_map[model_name][0])
        raw_p = float(raw_map[model_name][0])

        if cal_p >= t_blk:
            decision = "AUTO_BLOCK"
        elif cal_p >= t_rev:
            decision = "MANUAL_REVIEW"
        else:
            decision = "AUTO_APPROVE"

        amount = float(record.get("amount", 0.0))
        top_factors = self.explain_single(record, model_name, top_k=5)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return {
            "model_name": model_name,
            "raw_probability": round(raw_p, 6),
            "calibrated_probability": round(cal_p, 6),
            "decision": decision,
            "tau_review_used": round(t_rev, 6),
            "tau_block_used": round(t_blk, 6),
            "expected_dollar_risk": round(cal_p * amount, 2),
            "comparison_scores": {
                k: round(float(v[0]), 6) for k, v in cal_map.items()
            },
            "top_risk_factors": top_factors,
            "latency_ms": latency_ms,
            "history_available": has_velocity_history(record),
        }
