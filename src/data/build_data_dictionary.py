"""Module 1: Build complete Data Dictionary (Markdown + multi-sheet Excel) from enriched Parquet."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import pyarrow.parquet as pq

from src.config import (
    COST_CONFIG,
    DATA_DICTIONARY_MD_PATH,
    DATA_DICTIONARY_XLSX_PATH,
    ENRICHED_DATA_PATH,
    OpsConfig,
)
from src.data.generate_synthetic import P

# Generator parameters, so that the dictionary always states the values in use.
V: Dict[str, Any] = {name: value for name, (value, _, _) in P.items()}
OPS = OpsConfig()
_ATO, _MULE, _VELOCITY = V["fraud_archetype_probs"]


COLUMN_SPECS: List[Dict[str, str]] = [
    # (A) Base Kaggle PaySim Columns
    {
        "column_name": "step",
        "source": "Base (Kaggle PaySim)",
        "data_type": "int32",
        "unit": "hours",
        "valid_range": "1 to 743 (30-day simulation)",
        "generation_logic_and_assumptions": (
            "Hourly simulation time index from raw PaySim log (1 step = 1 hour). "
            "Used for chronological Temporal Split (Train/Val/Test) and velocity windows."
        ),
    },
    {
        "column_name": "type",
        "source": "Base (Kaggle PaySim)",
        "data_type": "string",
        "unit": "categorical",
        "valid_range": "{PAYMENT, TRANSFER, CASH_OUT, DEBIT, CASH_IN}",
        "generation_logic_and_assumptions": (
            "Payment/transaction mechanism from PaySim. Fraud in PaySim concentrates in "
            "TRANSFER and CASH_OUT."
        ),
    },
    {
        "column_name": "amount",
        "source": "Base (Kaggle PaySim)",
        "data_type": "float64",
        "unit": "USD-equivalent currency",
        "valid_range": "> 0.00 (up to ~92.4M)",
        "generation_logic_and_assumptions": (
            "Transaction monetary amount in local/platform currency units. Heavily right-skewed; "
            "drives direct financial exposure in the cost-based evaluation matrix."
        ),
    },
    {
        "column_name": "nameOrig",
        "source": "Base (Kaggle PaySim)",
        "data_type": "string",
        "unit": "identifier",
        "valid_range": "C<digits> (customer ID)",
        "generation_logic_and_assumptions": (
            "Originating customer account ID from PaySim. High-cardinality identifier; "
            "dropped as raw feature, audited for account repeat velocity."
        ),
    },
    {
        "column_name": "oldbalanceOrg",
        "source": "Base (Kaggle PaySim)",
        "data_type": "float64",
        "unit": "USD-equivalent currency",
        "valid_range": ">= 0.00",
        "generation_logic_and_assumptions": (
            "Originating account balance immediately before the transaction (pre-authorization safe)."
        ),
    },
    {
        "column_name": "newbalanceOrig",
        "source": "Base (Kaggle PaySim)",
        "data_type": "float64",
        "unit": "USD-equivalent currency",
        "valid_range": ">= 0.00",
        "generation_logic_and_assumptions": (
            "Originating account balance after transaction settlement. Audited in Module 2 for "
            "post-settlement leakage risk before deciding real-time serving exclusion."
        ),
    },
    {
        "column_name": "nameDest",
        "source": "Base (Kaggle PaySim)",
        "data_type": "string",
        "unit": "identifier",
        "valid_range": "C<digits> (customer) or M<digits> (merchant)",
        "generation_logic_and_assumptions": (
            "Recipient account/merchant ID from PaySim. Prefix 'M' denotes merchants; "
            "'C' denotes customer/counterparty accounts (supports counterparty velocity/risk)."
        ),
    },
    {
        "column_name": "oldbalanceDest",
        "source": "Base (Kaggle PaySim)",
        "data_type": "float64",
        "unit": "USD-equivalent currency",
        "valid_range": ">= 0.00 (0 for M* merchants)",
        "generation_logic_and_assumptions": (
            "Recipient balance before transaction (pre-authorization safe; 0 when recipient is M* merchant)."
        ),
    },
    {
        "column_name": "newbalanceDest",
        "source": "Base (Kaggle PaySim)",
        "data_type": "float64",
        "unit": "USD-equivalent currency",
        "valid_range": ">= 0.00",
        "generation_logic_and_assumptions": (
            "Recipient balance after transaction settlement. Audited in Module 2 for post-settlement leakage."
        ),
    },
    {
        "column_name": "isFraud",
        "source": "Base (Kaggle PaySim)",
        "data_type": "int8",
        "unit": "binary label",
        "valid_range": "{0, 1}",
        "generation_logic_and_assumptions": (
            "Ground-truth fraud target (1 = fraudulent transaction, 0 = legitimate)."
        ),
    },
    {
        "column_name": "isFlaggedFraud",
        "source": "Base (Kaggle PaySim)",
        "data_type": "int8",
        "unit": "binary legacy rule",
        "valid_range": "{0, 1}",
        "generation_logic_and_assumptions": (
            "PaySim legacy heuristic flag (>200,000 single transfer attempt). Audited in Module 2 and "
            "MUST be excluded from model features to prevent target/rule leakage."
        ),
    },
    # (B) Synthetic Contextual & Behavioral Columns
    {
        "column_name": "account_age_days",
        "source": "Synthetic (computed from customer history)",
        "data_type": "float32",
        "unit": "days",
        "valid_range": "0.1 to 2500.0 (sentinel -1.0 ~0.08% noise)",
        "generation_logic_and_assumptions": (
            f"Step of the row minus the account creation time of its synthetic customer. {V['new_account_share']:.1%} of customers "
            f"start young (exponential, mean {V['new_account_age_scale_days']:g} days, at most 30). The rest are "
            f"LogNormal({V['established_age_lognorm_mean']}, {V['established_age_lognorm_sigma']}). A new-account fraud makes its "
            f"customer young: LogNormal({V['mule_age_lognorm_mean']}, {V['mule_age_lognorm_sigma']}) days. "
            f"{V['age_sentinel_rate']:.2%} of rows get the parsing error -1."
        ),
    },
    {
        "column_name": "device_id",
        "source": "Synthetic (customer layer)",
        "data_type": "string",
        "unit": "hashed fingerprint",
        "valid_range": "DEV_<12-hex-chars>",
        "generation_logic_and_assumptions": (
            f"Hashed code of the device used. Each customer has 1, 2 or 3 known devices (shares {V['known_devices_weights']}) and "
            f"{V['shared_device_share']:.0%} of device slots come from {V['shared_pool_size']:,} shared devices. Any payment has a "
            f"{V['p_new_device_event']:.0%} chance of a one-off device. Fraud uses an unknown device with probability "
            f"{V['ato_p_unknown_device']:.0%} (account takeover), {V['mule_p_unknown_device']:.0%} (new account) or "
            f"{V['velocity_p_unknown_device']:.0%} (card testing)."
        ),
    },
    {
        "column_name": "is_new_device",
        "source": "Synthetic (computed from customer history)",
        "data_type": "int8",
        "unit": "binary flag",
        "valid_range": "{0, 1}",
        "generation_logic_and_assumptions": (
            f"1 if this customer has earlier rows and none of them used this device_id. 0 for the customer's first row. "
            f"It is never drawn from the label."
        ),
    },
    {
        "column_name": "browser_family",
        "source": "Synthetic (customer layer)",
        "data_type": "string",
        "unit": "categorical",
        "valid_range": "{Chrome, Safari, MobileWebView, Edge, Firefox, Other_Headless} (~0.8% NaN)",
        "generation_logic_and_assumptions": (
            f"Each customer has a preferred browser, used in {V['browser_stickiness']:.0%} of payments. Otherwise it is drawn from "
            f"{V['browser_probs']} (Chrome, Safari, MobileWebView, Edge, Firefox, Other_Headless). Same rule for fraud and "
            f"legitimate rows. {V['ua_blocked_rate']:.1%} are missing, as if the user agent was blocked."
        ),
    },
    {
        "column_name": "channel",
        "source": "Synthetic (customer layer)",
        "data_type": "string",
        "unit": "categorical",
        "valid_range": "{mobile_app, web, mobile_web} (~0.4% casing/whitespace noise)",
        "generation_logic_and_assumptions": (
            f"Each customer has a preferred channel, used in {V['channel_stickiness']:.0%} of payments. Otherwise it is drawn from "
            f"{V['channel_probs']} (mobile_app, web, mobile_web). Same rule for fraud and legitimate rows. "
            f"{V['channel_noise_rate']:.1%} get casing or whitespace errors for Module 3 to clean."
        ),
    },
    {
        "column_name": "billing_country",
        "source": "Synthetic (customer layer)",
        "data_type": "string",
        "unit": "ISO-3166 alpha-2",
        "valid_range": "15 e-commerce markets (US, GB, DE, FR, CA, AU, VN, SG, JP, BR, MX, IN, NG, RU, ID)",
        "generation_logic_and_assumptions": (
            f"One fixed country per customer, drawn from market weights in src/config.py. Same rule for fraud and legitimate rows."
        ),
    },
    {
        "column_name": "shipping_country",
        "source": "Synthetic (customer layer)",
        "data_type": "string",
        "unit": "ISO-3166 alpha-2",
        "valid_range": "15 e-commerce markets (same pool as billing_country)",
        "generation_logic_and_assumptions": (
            f"Equals the billing country, but {V['ship_country_diff']:.0%} of rows redraw it from the market weights. "
            f"New-account fraud redraws it from the higher-risk weights with probability {V['mule_p_shipping_diff']:.0%} "
            f"(drop address)."
        ),
    },
    {
        "column_name": "shipping_billing_mismatch",
        "source": "Synthetic (derived flag)",
        "data_type": "int8",
        "unit": "binary flag",
        "valid_range": "{0, 1}",
        "generation_logic_and_assumptions": (
            f"1 if shipping_country differs from billing_country, or if a domestic address mismatch was drawn "
            f"({V['domestic_mismatch']:.0%} of rows, such as gifts and office deliveries)."
        ),
    },
    {
        "column_name": "ip_country",
        "source": "Synthetic (customer layer)",
        "data_type": "string",
        "unit": "ISO-3166 alpha-2",
        "valid_range": "15 e-commerce markets (~1.5% NaN)",
        "generation_logic_and_assumptions": (
            f"Equals the billing country, but {V['ip_country_diff']:.0%} of rows redraw it from the market weights (travel, VPN). "
            f"Account takeover redraws it from the higher-risk weights with probability {V['ato_p_foreign_ip']:.0%}. "
            f"{V['geoip_timeout_rate']:.1%} are missing, as if the lookup timed out."
        ),
    },
    {
        "column_name": "ip_to_billing_distance_km",
        "source": "Synthetic (haversine distance plus noise)",
        "data_type": "float32",
        "unit": "kilometers",
        "valid_range": "1.0 to 19500.0 (~1.5% NaN, ~0.07% sentinel -999.0)",
        "generation_logic_and_assumptions": (
            f"Great-circle distance between the centres of ip_country and billing_country plus noise. Inside one country it is "
            f"LogNormal({V['ip_same_country_lognorm_mean']}, {V['ip_same_country_lognorm_sigma']}) km, from 1 to 450. "
            f"Missing when ip_country is missing. {V['dist_sentinel_rate']:.2%} of rows get the parsing error -999."
        ),
    },
    {
        "column_name": "failed_payment_attempts_24h",
        "source": "Synthetic (zero-inflated Poisson)",
        "data_type": "int16",
        "unit": "count (24h)",
        "valid_range": "0 to 20",
        "generation_logic_and_assumptions": (
            f"{V['failed_attempt_share']:.0%} of rows have 1 + Poisson({V['failed_attempt_poisson_lam']}) failed attempts, "
            f"the others have 0. Card-testing fraud draws 1 + Poisson({V['velocity_failed_lam']}) with probability "
            f"{V['velocity_p_failed']:.0%}."
        ),
    },
    {
        "column_name": "prior_tx_count_24h",
        "source": "Synthetic (computed from customer history)",
        "data_type": "int16",
        "unit": "count (24h)",
        "valid_range": "0 to 30",
        "generation_logic_and_assumptions": (
            f"Number of the same customer's payments in the 24 steps before this one, at most 30. It is counted, not drawn, so it "
            f"rises and falls with total traffic. Monitoring corrects for this."
        ),
    },
    {
        "column_name": "time_since_last_tx_hours",
        "source": "Synthetic (computed from customer history)",
        "data_type": "float32",
        "unit": "hours",
        "valid_range": "0.05 to 2160.0",
        "generation_logic_and_assumptions": (
            f"Hours since the same customer's previous payment, at least 0.05. For a first payment it is the account age in hours, "
            f"at most 2160."
        ),
    },
    {
        "column_name": "tx_hour_of_day",
        "source": "Derived from Base (step % 24)",
        "data_type": "int8",
        "unit": "hour (0-23)",
        "valid_range": "0 to 23",
        "generation_logic_and_assumptions": (
            "Circadian hour derived deterministically as step % 24 to capture time-of-day patterns."
        ),
    },
    {
        "column_name": "is_night_tx",
        "source": "Derived from Base (tx_hour_of_day)",
        "data_type": "int8",
        "unit": "binary flag",
        "valid_range": "{0, 1}",
        "generation_logic_and_assumptions": (
            "1 if tx_hour_of_day is in [0, 5] (late-night window), else 0."
        ),
    },
]


BUSINESS_KPIS: List[Dict[str, Any]] = [
    {
        "kpi_or_parameter": "Primary ML Metric — AUC-PR (Average Precision)",
        "target_or_value": "Maximize (baseline random ~0.0013)",
        "definition_and_rationale": (
            "Area under the Precision-Recall curve; robust under extreme class imbalance (<0.2% fraud), "
            "unlike ROC-AUC which can appear artificially inflated by massive true negatives."
        ),
    },
    {
        "kpi_or_parameter": "Operational Detection Metric — Recall @ FPR <= 1.0%",
        "target_or_value": f"FPR <= {COST_CONFIG.target_max_fpr:.1%}",
        "definition_and_rationale": (
            "Share of fraudulent transactions caught while keeping false-positive rate on legitimate "
            "orders below 1.0%."
        ),
    },
    {
        "kpi_or_parameter": "Queue Capacity Constraint — Manual Review Rate",
        "target_or_value": f"<= {COST_CONFIG.max_review_rate:.1%} of traffic",
        "definition_and_rationale": (
            "Upper bound on transactions routed to human fraud analysts in the Streamlit review queue."
        ),
    },
    {
        "kpi_or_parameter": "Cost Matrix — Missed Fraud (FN)",
        "target_or_value": f"amount + ${COST_CONFIG.chargeback_fee_usd:.2f} chargeback fee",
        "definition_and_rationale": (
            "Direct financial loss of undetected fraudulent order plus processor chargeback/dispute fee."
        ),
    },
    {
        "kpi_or_parameter": "Cost Matrix — Manual Review Cost",
        "target_or_value": f"${COST_CONFIG.manual_review_cost_usd:.2f} / reviewed order",
        "definition_and_rationale": (
            "Analyst labor and tooling cost for transactions in [tau_review, tau_block)."
        ),
    },
    {
        "kpi_or_parameter": "Cost Matrix — False Decline Friction (FP Auto-Block)",
        "target_or_value": f"${COST_CONFIG.false_decline_friction_cost_usd:.2f} / blocked legit order",
        "definition_and_rationale": (
            "Lost margin and customer churn/insult cost from incorrectly auto-blocking a legitimate buyer."
        ),
    },
    {
        "kpi_or_parameter": "Operations KPI — Net USD Saved per Analyst-Hour",
        "target_or_value": "Maximize on validation",
        "definition_and_rationale": (
            "Net savings against no analysts, divided by paid analyst hours. It shows whether one more analyst pays off."
        ),
    },
    {
        "kpi_or_parameter": "Operations Assumption — Analyst Capacity",
        "target_or_value": (
            f"{OPS.cases_per_analyst_hour} cases per hour at ${OPS.analyst_hour_cost_usd:.2f} per hour, "
            f"decision within {OPS.sla_hours} hours"
        ),
        "definition_and_rationale": "Limits how many cases people can check each hour in the queue simulation.",
    },
    {
        "kpi_or_parameter": "Operations Assumption — One-Time Password (OTP)",
        "target_or_value": (
            f"stops {OPS.otp_fraud_stop_rate:.0%} of fraud alone, {OPS.otp_after_review_stop_rate:.0%} of the fraud an analyst "
            "missed"
        ),
        "definition_and_rationale": (
            "Team assumption. A pilot must measure it before the routing optimiser is used on real payments."
        ),
    },
    {
        "kpi_or_parameter": "Primary Business KPI — Net Financial Loss Avoided",
        "target_or_value": "Maximize vs. Do-Nothing & Legacy Rule Baseline",
        "definition_and_rationale": (
            "Total fraud dollar exposure prevented minus review and false-decline friction costs."
        ),
    },
]


SYNTHETIC_ASSUMPTIONS: List[Dict[str, str]] = [
    {
        "aspect": "Customer Layer",
        "assumption_and_justification": (
            f"Rows are assigned at random to synthetic customers with {V['tx_per_customer_min']} to "
            f"{V['tx_per_customer_max']} payments each. History columns are then computed from those payments, "
            "so they agree with each other. PaySim itself has almost no repeat senders."
        ),
    },
    {
        "aspect": "Fraud Archetype Mixture",
        "assumption_and_justification": (
            f"Fraud rows are {_ATO:.0%} account takeover, {_MULE:.0%} new account and {_VELOCITY:.0%} card testing. "
            "Each type changes a few events, such as the device or the failed attempts. This is the only step that "
            "reads isFraud."
        ),
    },
    {
        "aspect": "Anti-Leakage Guardrail",
        "assumption_and_justification": (
            f"Generation stops if a single drawn numeric column, or all synthetic columns together, exceeds ROC-AUC "
            f"{V['max_auc_hard']}. A separate model checks their joint signal on steps 341-400 and excludes "
            "out-of-time data. See [the test-window report](../reports/leakage_multivariate.json)."
        ),
    },
    {
        "aspect": "Telemetry Noise Injection",
        "assumption_and_justification": (
            f"Missing GeoIP ({V['geoip_timeout_rate']:.1%}), missing user agent ({V['ua_blocked_rate']:.1%}), channel "
            f"casing errors ({V['channel_noise_rate']:.1%}) and the values -1 and -999 are added without reading the "
            "label. Module 2 audits them and Module 3 cleans them."
        ),
    },
    {
        "aspect": "Temporal Consistency",
        "assumption_and_justification": (
            "prior_tx_count_24h, failed_payment_attempts_24h and time_since_last_tx_hours describe the period before "
            "the payment, so they are known before approval."
        ),
    },
    {
        "aspect": "Source of the Parameters",
        "assumption_and_justification": (
            "All rates are team assumptions listed in [synthetic_parameters.csv](../reports/synthetic_parameters.csv). "
            "Lifts on these columns test the system. They are not findings about real fraud. "
            "See [the design document](synthetic_data_design.md)."
        ),
    },
]


def validate_schema_parity(parquet_path: str) -> List[str]:
    """Ensure 100% column parity between generated Parquet schema and COLUMN_SPECS."""
    schema = pq.read_schema(parquet_path)
    actual_cols = list(schema.names)
    spec_cols = [row["column_name"] for row in COLUMN_SPECS]

    missing_in_spec = sorted(set(actual_cols) - set(spec_cols))
    extra_in_spec = sorted(set(spec_cols) - set(actual_cols))
    if missing_in_spec or extra_in_spec:
        raise AssertionError(
            f"Data Dictionary parity failed! Missing in spec: {missing_in_spec}, Extra: {extra_in_spec}"
        )
    print(f"[parity] Verified 100% column parity ({len(actual_cols)} columns).")
    return actual_cols


def _df_to_md_table(rows: List[Dict[str, Any]], headers: List[str]) -> str:
    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = [
        "| " + " | ".join(str(r.get(h, "")).replace("|", "\\|") for h in headers) + " |"
        for r in rows
    ]
    return "\n".join([header_line, sep_line, *body])


def write_markdown_dictionary(md_path: str) -> None:
    """Write grouped Markdown Data Dictionary."""
    base_rows = [r for r in COLUMN_SPECS if r["source"].startswith("Base")]
    synth_rows = [r for r in COLUMN_SPECS if not r["source"].startswith("Base")]
    cols = [
        "column_name",
        "source",
        "data_type",
        "unit",
        "valid_range",
        "generation_logic_and_assumptions",
    ]

    md_parts = [
        "# Data Dictionary — Real-Time E-Commerce Payment Fraud Detection",
        "",
        f"Total Columns: **{len(COLUMN_SPECS)}** (11 Base Kaggle PaySim + {len(synth_rows)} Synthetic / Derived Contextual Fields)",
        "",
        "## A. Base Kaggle PaySim Columns",
        "",
        _df_to_md_table(base_rows, cols),
        "",
        "## B. Synthetic Contextual & Behavioral Columns",
        "",
        _df_to_md_table(synth_rows, cols),
        "",
        "## C. Simulated Telemetry Imperfections & Synthetic Assumptions",
        "",
        _df_to_md_table(SYNTHETIC_ASSUMPTIONS, ["aspect", "assumption_and_justification"]),
        "",
        "## D. Business Problem & Key Performance Indicators (KPIs)",
        "",
        _df_to_md_table(
            BUSINESS_KPIS,
            ["kpi_or_parameter", "target_or_value", "definition_and_rationale"],
        ),
        "",
    ]

    out = Path(md_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md_parts), encoding="utf-8")
    print(f"[save] Wrote Markdown data dictionary to {out}")


def _write_styled_sheet(
    ws: openpyxl.worksheet.worksheet.Worksheet,
    rows: List[Dict[str, Any]],
    headers: List[str],
) -> None:
    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=11)
    body_align = Alignment(vertical="top", wrap_text=True)

    ws.append(headers)
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for r_idx, row in enumerate(rows, start=2):
        for c_idx, h in enumerate(headers, start=1):
            cell = ws.cell(row=r_idx, column=c_idx, value=str(row.get(h, "")))
            cell.alignment = body_align

    ws.freeze_panes = "A2"
    for c_idx, h in enumerate(headers, start=1):
        max_len = max([len(h)] + [min(65, len(str(r.get(h, "")))) for r in rows])
        ws.column_dimensions[get_column_letter(c_idx)].width = max(14, min(68, max_len + 4))


def write_excel_dictionary(xlsx_path: str) -> None:
    """Write formatted multi-sheet Excel Data Dictionary."""
    wb = openpyxl.Workbook()
    ws1 = wb.active
    ws1.title = "Data_Dictionary"
    _write_styled_sheet(
        ws1,
        COLUMN_SPECS,
        [
            "column_name",
            "source",
            "data_type",
            "unit",
            "valid_range",
            "generation_logic_and_assumptions",
        ],
    )

    ws2 = wb.create_sheet("Business_KPIs_Cost_Matrix")
    _write_styled_sheet(
        ws2,
        BUSINESS_KPIS,
        ["kpi_or_parameter", "target_or_value", "definition_and_rationale"],
    )

    ws3 = wb.create_sheet("Synthetic_Assumptions")
    _write_styled_sheet(
        ws3,
        SYNTHETIC_ASSUMPTIONS,
        ["aspect", "assumption_and_justification"],
    )

    out = Path(xlsx_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    print(f"[save] Wrote Excel data dictionary to {out}")


def build_all(
    parquet_path: str = ENRICHED_DATA_PATH,
    md_path: str = DATA_DICTIONARY_MD_PATH,
    xlsx_path: str = DATA_DICTIONARY_XLSX_PATH,
) -> None:
    """Validate parity and generate Markdown + Excel data dictionary deliverables."""
    validate_schema_parity(parquet_path)
    write_markdown_dictionary(md_path)
    write_excel_dictionary(xlsx_path)


if __name__ == "__main__":
    build_all()
