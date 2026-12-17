"""Compute the hourly workload and fraud value evidence for queue prioritization."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import TEST_IN_REGIME_MAX_STEP, TRAIN_MAX_STEP, VAL_MAX_STEP

SPLITS = {
    "val": ("val_clean.parquet", TRAIN_MAX_STEP + 1, VAL_MAX_STEP),
    "test": ("test_in_regime_clean.parquet", VAL_MAX_STEP + 1, TEST_IN_REGIME_MAX_STEP),
}
VALUE_CUTS = (1, 5, 10, 20)


def summarize(split: pd.DataFrame, first_hour: int, last_hour: int) -> tuple[dict, dict, np.ndarray, pd.Series]:
    """Report concentration among fraud only and volume over all hours, including zeros."""
    if split.empty or not split["step"].between(first_hour, last_hour).all():
        raise ValueError(f"Missing rows or out-of-split steps for {first_hour}–{last_hour}")
    amounts = np.sort(split.loc[split["isFraud"].eq(1), "amount"].to_numpy(dtype=float))[::-1]
    total_usd = float(amounts.sum())
    cumulative = np.r_[0.0, amounts.cumsum()]
    shares = {
        f"top_{k}_pct": float(cumulative[int(np.ceil(len(amounts) * k / 100))] / total_usd)
        if total_usd else None for k in VALUE_CUTS
    }
    counts = split.groupby("step").size().reindex(range(first_hour, last_hour + 1), fill_value=0)
    value = {"fraud_cases": len(amounts), "fraud_usd": total_usd, "value_share": shares}
    volume = {
        "step_from": first_hour, "step_to": last_hour, "n_hours": len(counts),
        "n_transactions": len(split), "mean_transactions_per_hour": float(counts.mean()),
        "p95_transactions_per_hour": float(counts.quantile(0.95)),
        "max_transactions_per_hour": int(counts.max()),
    }
    return value, volume, cumulative / total_usd if total_usd else cumulative, counts


def collect_eda_evidence(processed_dir: Path, figures_dir: Path) -> dict:
    figures_dir.mkdir(parents=True, exist_ok=True)
    value, workload, sources = {}, {}, {}
    fig_value, ax_value = plt.subplots(figsize=(7, 4))
    fig_hours, ax_hours = plt.subplots(figsize=(8, 4))
    try:
        for split, (filename, first, last) in SPLITS.items():
            path = processed_dir / filename
            data = pd.read_parquet(path, columns=["step", "amount", "isFraud"])
            value[split], workload[split], curve, counts = summarize(data, first, last)
            sources[split] = filename
            ax_value.plot(np.linspace(0, 100, len(curve)), curve * 100, label=split)
            ax_hours.plot(counts.index, counts, label=split)

        ax_value.plot([0, 100], [0, 100], linestyle=":", color="gray", label="Equal value per case")
        ax_value.set(title="Concentration of fraudulent transaction value",
                     xlabel="Largest fraud transactions (% of fraud cases)",
                     ylabel="Cumulative share of fraudulent amount (%)")
        ax_hours.set(title="Hourly volume and potential queue load",
                     xlabel="PaySim step (hour)", ylabel="Transactions per hour")
        for fig, ax, filename in (
            (fig_value, ax_value, "m2_10_fraud_value_concentration.png"),
            (fig_hours, ax_hours, "m2_11_hourly_volume.png"),
        ):
            ax.legend()
            ax.grid(alpha=0.2)
            fig.text(0.11, 0.02, "Source: validation and in-regime test cleaned PaySim splits (v2)", fontsize=8)
            fig.tight_layout(rect=(0, 0.05, 1, 1))
            fig.savefig(figures_dir / filename, dpi=160)
    finally:
        plt.close(fig_value)
        plt.close(fig_hours)
    return {"fraud_value_concentration": value, "hourly_volume": workload,
            "operating_evidence_sources": sources}
