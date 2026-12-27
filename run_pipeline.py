"""Run the fraud-detection pipeline stage by stage.

Examples:
  python run_pipeline.py --list
  python run_pipeline.py --to-step 4            # B02 acceptance: up to features
  python run_pipeline.py --from-step 6           # resume at training
  DATA_VERSION=v3 python run_pipeline.py --from-step 3
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STAGES = [
    (1, "generate_enriched_dataset", "src.data.generate_synthetic"),
    (2, "run_eda", "src.eda.run_eda"),
    (3, "clean_and_split", "src.data.clean"),
    (4, "build_features", "src.features.build_features"),
    (5, "run_imbalance_and_feature_audit", "src.features.imbalance_benchmark"),
    (6, "train_classical_models", "src.models.train_classical"),
    (7, "train_dl_models", "src.models.train_dl"),
    (8, "evaluate_and_explain", "src.models.evaluate_and_explain"),
    (9, "shap_reference", "src.models.explain_blend --reference-only"),
    (10, "serving_replay", "src.models.serving_replay"),
    (11, "explain_blend", "src.models.explain_blend"),
    (12, "serving_evidence", "src.models.run_serving_evidence"),
    (13, "benchmark_replay", "src.models.benchmark_replay"),
    (14, "ops_capacity", "src.ops.run_capacity"),
    (15, "optimal_routing", "src.ops.optimal_routing"),
    (16, "run_oot_monitoring", "src.monitoring.run_oot_monitoring"),
    (17, "ablation", "src.models.ablation"),
    (18, "cost_sensitive", "src.models.cost_sensitive"),
    (19, "threshold_exchange", "src.models.threshold_exchange"),
]


def resolve(value: str) -> int:
    """Accept a stage number or name."""
    for num, name, _ in STAGES:
        if value == str(num) or value == name:
            return num
    sys.exit(f"Unknown stage '{value}'. Use --list to see valid stages.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Fraud detection pipeline runner")
    ap.add_argument("--from-step", default="1", help="stage number or name (default 1)")
    ap.add_argument("--to-step", default=str(len(STAGES)), help="stage number or name (default last)")
    ap.add_argument("--list", action="store_true", help="print stages and exit")
    args = ap.parse_args()

    if args.list:
        for num, name, module in STAGES:
            print(f"{num}  {name:34s} {module}")
        return

    start, end = resolve(args.from_step), resolve(args.to_step)
    if start > end:
        sys.exit("--from-step must not be after --to-step")

    env = os.environ.copy()
    env.setdefault("DATA_VERSION", "v3")
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")

    # Only stage 1 reads the raw PaySim CSV
    if start == 1:
        raw = Path(env.get("RAW_DATA_PATH", "data/raw/PS_20174392719_1491204439457_log.csv"))
        raw = raw if raw.is_absolute() else ROOT / raw
        if not raw.is_file():
            sys.exit(
                f"Raw dataset not found: {raw}\n"
                "Download PaySim from Kaggle into data/raw/ or set RAW_DATA_PATH."
            )

    print(f"DATA_VERSION={env['DATA_VERSION']}  stages {start}-{end}")
    t_all = time.time()
    for num, name, module in STAGES:
        if not start <= num <= end:
            continue
        if num >= 9 and env["DATA_VERSION"] != "v3":
            print(f"Skipping {name}: the deployed evaluation is for v3.")
            continue
        print(f"\n=== Stage {num}/{len(STAGES)}: {name} ({module}) ===", flush=True)
        t0 = time.time()
        rc = subprocess.run([sys.executable, "-m", *module.split()], cwd=ROOT, env=env).returncode
        elapsed = time.time() - t0
        if rc != 0:
            sys.exit(
                f"\nStage {num} ({name}) failed after {elapsed:.0f}s (exit code {rc}).\n"
                f"Resume with: python run_pipeline.py --from-step {num}"
            )
        print(f"=== Stage {num} done in {elapsed:.0f}s ===", flush=True)
    print(f"\nPipeline finished in {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
