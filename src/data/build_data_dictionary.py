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
_STOLEN, _MULE, _TRICKED = V["fraud_archetype_probs"]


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
    # (B) Synthetic context columns, in the order of the enriched file
    {
        "column_name": "customer_id",
        "source": "Synthetic (customer layer)",
        "data_type": "string",
        "unit": "identifier",
        "valid_range": "CUS_<7 digits>",
        "generation_logic_and_assumptions": (
            f"Synthetic customer who makes the payment. PaySim has almost no repeat senders, so payments of the same hour are grouped into "
            f"sessions of 1 to 3 (shares {V['session_size_probs']}) and each session goes to a customer. Customers differ in activity and "
            f"spending level. Used only to look up history, never as a model input."
        ),
    },
    {
        "column_name": "account_age_days",
        "source": "Synthetic (computed from customer history)",
        "data_type": "float32",
        "unit": "days",
        "valid_range": "0.1 to 2500.0 (about 0.08% have the error value -1.0)",
        "generation_logic_and_assumptions": (
            f"Hours since the account was created, divided by 24. {V['new_account_share']:.0%} of customers start young "
            f"(exponential, mean {V['new_account_age_scale_days']:g} days, at most 30). The rest follow "
            f"LogNormal({V['established_age_lognorm_mean']}, {V['established_age_lognorm_sigma']}). Mule accounts are young: "
            f"LogNormal({V['mule_age_lognorm_mean']}, {V['mule_age_lognorm_sigma']}) days at their first payment."
        ),
    },
    {
        "column_name": "device_id",
        "source": "Synthetic (customer layer)",
        "data_type": "string",
        "unit": "hashed fingerprint",
        "valid_range": "DEV_<12 hex characters>",
        "generation_logic_and_assumptions": (
            f"Hashed code of the device used. A customer has 1, 2 or 3 devices (shares {V['known_devices_weights']}). "
            f"{V['shared_device_share']:.0%} of device slots are shared with other customers, {V['device_replaced_share']:.1%} of customers switch "
            f"to a new main device in the month, and {V['one_off_device_rate']:.0%} of sessions use a device never seen again. Stolen-credential "
            f"attacks come from the attacker's device in {V['ato_p_attacker_device']:.0%} of cases. {V['ring_device_share']:.0%} of attacker "
            f"sessions reuse one of {V['ring_devices']} ring devices. Lookup key only."
        ),
    },
    {
        "column_name": "is_new_device",
        "source": "Synthetic (computed from customer history)",
        "data_type": "int8",
        "unit": "binary flag",
        "valid_range": "{0, 1}",
        "generation_logic_and_assumptions": (
            f"1 if this customer has earlier payments and none of them used this device. 0 for the customer's first payment. Computed, never drawn."
        ),
    },
    {
        "column_name": "device_age_hours",
        "source": "Synthetic (computed from customer history)",
        "data_type": "float32",
        "unit": "hours",
        "valid_range": "0 to 742",
        "generation_logic_and_assumptions": (
            f"Hours since this customer first used this device in the data. 0 for a first use. Computed, never drawn."
        ),
    },
    {
        "column_name": "browser_family",
        "source": "Synthetic (customer layer)",
        "data_type": "string",
        "unit": "categorical",
        "valid_range": "{Chrome, Safari, MobileWebView, Edge, Firefox, Other_Headless}, some missing",
        "generation_logic_and_assumptions": (
            f"Set by the device: phones use shares {V['mobile_browser_probs']} and computers {V['desktop_browser_probs']}, in the order of the "
            f"valid values. The app reports MobileWebView. {V['attacker_headless']:.0%} of attacker devices report an unusual or automated browser. "
            f"{V['ua_blocked_rate']:.1%} of web payments have no user agent."
        ),
    },
    {
        "column_name": "channel",
        "source": "Synthetic (customer layer)",
        "data_type": "string",
        "unit": "categorical",
        "valid_range": "{mobile_app, web, mobile_web} (about 0.4% have casing or spacing errors)",
        "generation_logic_and_assumptions": (
            f"Computers use the web. Phones use the app in {V['app_share_on_mobile']:.0%} of sessions and the mobile site otherwise. "
            f"{V['mobile_share']:.0%} of devices are phones. {V['channel_noise_rate']:.1%} get casing or spacing errors for Module 3 to clean."
        ),
    },
    {
        "column_name": "billing_country",
        "source": "Synthetic (customer layer)",
        "data_type": "string",
        "unit": "ISO 3166 alpha-2",
        "valid_range": "15 markets (US, GB, DE, FR, CA, AU, VN, SG, JP, BR, MX, IN, NG, RU, ID)",
        "generation_logic_and_assumptions": (
            f"One fixed country per customer, drawn from the market weights in src/config.py. Fraud uses the same customers, so the country "
            f"itself carries no fraud signal."
        ),
    },
    {
        "column_name": "shipping_country",
        "source": "Synthetic (customer layer)",
        "data_type": "string",
        "unit": "ISO 3166 alpha-2",
        "valid_range": "Same 15 markets",
        "generation_logic_and_assumptions": (
            f"The billing country, except in {V['ship_country_diff']:.0%} of sessions. Attackers send goods to another address in "
            f"{V['ato_p_drop_address']:.0%} (stolen credentials) and {V['mule_p_drop_address']:.0%} (mule account) of attacks."
        ),
    },
    {
        "column_name": "shipping_billing_mismatch",
        "source": "Synthetic (derived flag)",
        "data_type": "int8",
        "unit": "binary flag",
        "valid_range": "{0, 1}",
        "generation_logic_and_assumptions": (
            f"1 if the shipping country differs from the billing country, or if the address differs inside the country "
            f"({V['domestic_mismatch']:.0%} of sessions, such as gifts and offices)."
        ),
    },
    {
        "column_name": "ip_country",
        "source": "Synthetic (customer layer)",
        "data_type": "string",
        "unit": "ISO 3166 alpha-2",
        "valid_range": "Same 15 markets, some missing",
        "generation_logic_and_assumptions": (
            f"The billing country, except on trips ({V['traveller_share']:.0%} of customers travel 3 to 10 days) and VPN sessions "
            f"({V['vpn_session_rate']:.0%}). Stolen-credential attacks redraw it with probability {V['ato_p_foreign_ip']:.0%}. The lookup fails in "
            f"{V['geoip_timeout_app']:.0%} of app payments and {V['geoip_timeout_web']:.0%} of web payments."
        ),
    },
    {
        "column_name": "ip_to_billing_distance_km",
        "source": "Synthetic (great-circle distance plus noise)",
        "data_type": "float32",
        "unit": "kilometres",
        "valid_range": "1.0 to 19500.0, some missing (about 0.07% have the error value -999.0)",
        "generation_logic_and_assumptions": (
            f"Inside one country: the customer's usual distance, LogNormal({V['ip_home_lognorm_mean']}, {V['ip_home_lognorm_sigma']}), with noise "
            f"per session, at most 450 km. Between countries: distance between country centres plus noise. Missing when ip_country is missing."
        ),
    },
    {
        "column_name": "failed_payment_attempts_24h",
        "source": "Synthetic (drawn)",
        "data_type": "int16",
        "unit": "count (24h)",
        "valid_range": "0 to 20",
        "generation_logic_and_assumptions": (
            f"Failed attempts before the payment. Each attempt fails with probability {V['decline_rate']:.0%}, so the count is geometric. "
            f"In stolen-credential attacks, {V['ato_p_failed']:.0%} have 1 + Poisson({V['ato_failed_lam']}) failed attempts."
        ),
    },
    {
        "column_name": "prior_tx_count_1h",
        "source": "Synthetic (computed from customer history)",
        "data_type": "int16",
        "unit": "count (1h)",
        "valid_range": "0 to 30",
        "generation_logic_and_assumptions": (
            f"Earlier payments by the same customer in the same hour. Rows of one hour keep their PaySim order. Counted, never drawn."
        ),
    },
    {
        "column_name": "prior_tx_count_24h",
        "source": "Synthetic (computed from customer history)",
        "data_type": "int16",
        "unit": "count (24h)",
        "valid_range": "0 to 60",
        "generation_logic_and_assumptions": (
            f"Earlier payments by the same customer in the last 24 hours. Counted, never drawn, so it rises and falls with total traffic."
        ),
    },
    {
        "column_name": "time_since_last_tx_hours",
        "source": "Synthetic (computed from customer history)",
        "data_type": "float32",
        "unit": "hours",
        "valid_range": "0.25 to 2160.0",
        "generation_logic_and_assumptions": (
            f"Hours since the same customer's previous payment, at least 0.25. For a first payment it is the account age in hours, at most 2160."
        ),
    },
    {
        "column_name": "is_first_customer_tx",
        "source": "Synthetic (computed from customer history)",
        "data_type": "int8",
        "unit": "binary flag",
        "valid_range": "{0, 1}",
        "generation_logic_and_assumptions": (
            f"1 for the customer's first payment in the data, else 0."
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
        "aspect": "Customers and sessions",
        "assumption_and_justification": (
            "Each customer has a spending level, a country, an account age and 1 to 3 devices. History columns are computed "
            "from the customer's own payments, so they agree with each other."
        ),
    },
    {
        "aspect": "Fraud attacks",
        "assumption_and_justification": (
            f"97% of PaySim frauds are a TRANSFER and a CASH_OUT of the same amount in the same hour. Each pair is one attack on "
            f"one customer: {_STOLEN:.0%} stolen credentials, {_MULE:.0%} mule accounts and {_TRICKED:.0%} manipulated payers. "
            "This is the only step that reads isFraud."
        ),
    },
    {
        "aspect": "Honest customers who look unusual",
        "assumption_and_justification": (
            "Honest customers also travel, use a VPN, buy new phones, share devices and send gifts. One unusual signal is "
            "therefore weak evidence of fraud."
        ),
    },
    {
        "aspect": "Leakage guard",
        "assumption_and_justification": (
            f"Generation stops if one drawn column alone ranks fraud with a ROC-AUC above {V['max_single_auc']}, or if accounts "
            f"younger than 7 days have a fraud rate more than {V['max_group_lift']:g} times the average."
        ),
    },
    {
        "aspect": "Errors in the data",
        "assumption_and_justification": (
            "Missing locations, missing browsers, casing errors and the values -1 and -999 are added without reading the label. "
            "Module 2 finds them and Module 3 cleans them."
        ),
    },
    {
        "aspect": "Source of the parameters",
        "assumption_and_justification": (
            "Rates come from published figures where we found one. The others are team assumptions. Each has its source and reason "
            "in [synthetic_parameters.csv](../reports/synthetic_parameters.csv) and [the design document](synthetic_data_design.md). "
            "Lifts on these columns test the system. They are not findings about real fraud."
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
