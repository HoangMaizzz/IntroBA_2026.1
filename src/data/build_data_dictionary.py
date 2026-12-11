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
)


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
        "source": "Synthetic (NumPy LogNormal Mixture)",
        "data_type": "float32",
        "unit": "days",
        "valid_range": "0.1 to 2500.0 (sentinel -1.0 ~0.08% noise)",
        "generation_logic_and_assumptions": (
            "Legit accounts follow a 2-component mixture: 3.5% genuine new shoppers via "
            "Exponential(scale=5d, <=30d) and 96.5% returning shoppers via LogNormal(mu=5.15, sigma=1.02). "
            "Fraud blends 3 archetypes: New-Account (40%, LogNormal(2.0, 1.05)), Account Takeover "
            "(40%, LogNormal(5.0, 1.05)), and Velocity (20%, LogNormal(3.5, 1.10))."
        ),
    },
    {
        "column_name": "device_id",
        "source": "Synthetic (Faker + BLAKE2b Pool)",
        "data_type": "string",
        "unit": "hashed fingerprint",
        "valid_range": "DEV_<10-hex-chars>",
        "generation_logic_and_assumptions": (
            "Hashed device fingerprint seeded via Faker user-agent & UUID pools (350k general "
            "devices + 6k shared/household/emulator pool). Legit uses shared pool 6%; fraud 26% "
            "(heavy-head geometric sampling) to enable realistic device-velocity features in Module 4."
        ),
    },
    {
        "column_name": "is_new_device",
        "source": "Synthetic (Bernoulli by Archetype)",
        "data_type": "int8",
        "unit": "binary flag",
        "valid_range": "{0, 1}",
        "generation_logic_and_assumptions": (
            "1 if device_id has not been previously linked to the customer account. "
            "Probabilities: 14% legit, 62% ATO fraud, 42% New-Account fraud, 34% Velocity fraud."
        ),
    },
    {
        "column_name": "browser_family",
        "source": "Synthetic (Faker UA Distribution)",
        "data_type": "string",
        "unit": "categorical",
        "valid_range": "{Chrome, Safari, MobileWebView, Edge, Firefox, Other_Headless} (~0.8% NaN)",
        "generation_logic_and_assumptions": (
            "Client browser/runtime family. Legit skewed to Chrome/Safari (68%); fraud has elevated "
            "Other_Headless (13% vs 2%) and MobileWebView (23% vs 16%). ~0.8% missing simulates UA blocking."
        ),
    },
    {
        "column_name": "channel",
        "source": "Synthetic (Categorical Sampling)",
        "data_type": "string",
        "unit": "categorical",
        "valid_range": "{mobile_app, web, mobile_web} (~0.4% casing/whitespace noise)",
        "generation_logic_and_assumptions": (
            "Checkout channel: legit favors mobile_app (50%); fraud shifts toward web (44%) and "
            "mobile_web (26%). Includes ~0.4% casing/whitespace drift ('Web', 'MOBILE_APP') for Module 3."
        ),
    },
    {
        "column_name": "billing_country",
        "source": "Synthetic (Weighted Country Pool)",
        "data_type": "string",
        "unit": "ISO-3166 alpha-2",
        "valid_range": "15 e-commerce markets (US, GB, DE, FR, CA, AU, VN, SG, JP, BR, MX, IN, NG, RU, ID)",
        "generation_logic_and_assumptions": (
            "Cardholder billing country sampled from realistic global e-commerce market share weights "
            "(identical prior for legit & fraud so country alone is non-leaking)."
        ),
    },
    {
        "column_name": "shipping_country",
        "source": "Synthetic (Conditional Country Match)",
        "data_type": "string",
        "unit": "ISO-3166 alpha-2",
        "valid_range": "15 e-commerce markets (same pool as billing_country)",
        "generation_logic_and_assumptions": (
            "Order shipping destination. Matches billing_country in 94% of legit orders and 72% of "
            "fraud orders; cross-border mismatches sample from market/risk-tilted destination pools."
        ),
    },
    {
        "column_name": "shipping_billing_mismatch",
        "source": "Synthetic (Composite Risk Flag)",
        "data_type": "int8",
        "unit": "binary flag",
        "valid_range": "{0, 1}",
        "generation_logic_and_assumptions": (
            "1 if shipping_country != billing_country OR domestic shipping/billing street mismatch "
            "(8% legit gift/office deliveries vs 26% fraud drop-address divergence)."
        ),
    },
    {
        "column_name": "ip_country",
        "source": "Synthetic (Conditional GeoIP)",
        "data_type": "string",
        "unit": "ISO-3166 alpha-2",
        "valid_range": "15 e-commerce markets (~1.5% NaN)",
        "generation_logic_and_assumptions": (
            "GeoIP country of checkout session. Matches billing_country 92% for legit (8% travel/VPN) "
            "and 65% for fraud (35% proxy/foreign attacker). ~1.5% NaN simulates GeoIP lookup timeout."
        ),
    },
    {
        "column_name": "ip_to_billing_distance_km",
        "source": "Synthetic (Haversine + Jitter)",
        "data_type": "float32",
        "unit": "kilometers",
        "valid_range": "1.0 to 19500.0 (~1.5% NaN, ~0.07% sentinel -999.0)",
        "generation_logic_and_assumptions": (
            "Great-circle Haversine distance between ip_country and billing_country centroids plus "
            "intra-country log-normal jitter (1–450 km when same country). Missing when ip_country is NaN."
        ),
    },
    {
        "column_name": "failed_payment_attempts_24h",
        "source": "Synthetic (Zero-Inflated Poisson)",
        "data_type": "int16",
        "unit": "count (24h)",
        "valid_range": "0 to 20",
        "generation_logic_and_assumptions": (
            "Declined payment attempts in prior 24h. Zero for 83% of legit orders (17% draw "
            "1 + Poisson(0.85)) vs 55% New/ATO and 32% Velocity/Card-Testing fraud; positive "
            "fraud counts drawn from shifted Poisson(1.6 / 3.2)."
        ),
    },
    {
        "column_name": "prior_tx_count_24h",
        "source": "Synthetic (Poisson Velocity)",
        "data_type": "int16",
        "unit": "count (24h)",
        "valid_range": "0 to 30",
        "generation_logic_and_assumptions": (
            "Pre-transaction 24h order frequency on account: Poisson(0.55) for legit; "
            "Poisson(0.9 / 1.4 / 3.1) for ATO / New-Account / Velocity fraud."
        ),
    },
    {
        "column_name": "time_since_last_tx_hours",
        "source": "Synthetic (LogNormal Recency)",
        "data_type": "float32",
        "unit": "hours",
        "valid_range": "0.02 to 2160.0",
        "generation_logic_and_assumptions": (
            "Elapsed hours since customer's prior transaction. Short bursts in Velocity fraud "
            "(median ~2.5h) vs dormant spike in ATO fraud (median ~45h) vs legit (median ~33h)."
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
        "kpi_or_parameter": "Primary Business KPI — Net Financial Loss Avoided",
        "target_or_value": "Maximize vs. Do-Nothing & Legacy Rule Baseline",
        "definition_and_rationale": (
            "Total fraud dollar exposure prevented minus review and false-decline friction costs."
        ),
    },
]


SYNTHETIC_ASSUMPTIONS: List[Dict[str, str]] = [
    {
        "aspect": "Fraud Archetype Mixture",
        "assumption_and_justification": (
            "Fraudulent orders are split 40% New-Account Fraud, 40% Account Takeover (established "
            "accounts), and 20% Velocity/Card-Testing so no single synthetic attribute trivially separates fraud."
        ),
    },
    {
        "aspect": "Anti-Leakage Guardrail",
        "assumption_and_justification": (
            "Every individual synthetic feature is validated to have directional single-feature ROC-AUC <= 0.85 "
            "on a 500k stratified sample, ensuring models must combine non-linear signals."
        ),
    },
    {
        "aspect": "Telemetry Noise Injection",
        "assumption_and_justification": (
            "Realistic production flaws (~1.5% GeoIP NaN, ~0.8% UA NaN, ~0.4% channel casing drift, "
            "~0.15% sentinel -1/-999) are explicitly injected and audited in Module 2 -> cleaned in Module 3."
        ),
    },
    {
        "aspect": "Temporal Consistency",
        "assumption_and_justification": (
            "Pre-transaction counters (prior_tx_count_24h, failed_payment_attempts_24h, time_since_last_tx_hours) "
            "represent strictly pre-authorization history available before approval."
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
