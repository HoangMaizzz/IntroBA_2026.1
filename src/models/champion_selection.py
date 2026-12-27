"""Pick the cheapest model on validation among those within the review and false-block limits."""

from src.config import COST_CONFIG


def meets_guardrails(policy, config=COST_CONFIG):
    return (policy["review_rate"] <= config.max_review_rate
            and policy["auto_block_fpr"] <= config.target_max_fpr)


def select_champion(rows, config=COST_CONFIG):
    eligible = []
    for row in rows:
        policy = row["val_policy"]
        passed = meets_guardrails(policy, config)
        print(f"{row['model_key']:24} val_cost=${policy['total_cost_usd']:,.2f} "
              f"review={policy['review_rate']:.4%} block_FPR={policy['auto_block_fpr']:.4%} "
              f"eligible={passed}")
        if passed:
            eligible.append(row)
    if not eligible:
        raise ValueError("No candidate meets both validation guardrails")
    winner = min(eligible, key=lambda r: (r["val_policy"]["total_cost_usd"],
                                          -r["val_metrics"]["auc_pr"], r["model_key"]))
    print(f"Selected champion: {winner['model_key']}")
    return winner
