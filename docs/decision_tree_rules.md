# Shallow Decision Tree & Analytical Cost Decision Tree (`v2`)

## 1. Interpretable Shallow Decision Tree Baseline (`max_depth=4`, `min_samples_leaf=500`)
- **Validation AUC-PR:** `0.01629` | **Test AUC-PR:** `0.01749`
- **Structure:** Depth `4`, `10` leaf nodes, single-row CPU latency `1.1603 ms`.
- **Visualizations:** [Shallow Tree](../../reports/figures/m5_00_shallow_tree.png) | [Cost Decision Tree](../../reports/figures/m5_00b_cost_decision_tree.png) | Full text rules: `reports/decision_tree_rules.txt`.

### Top 3 Human-Readable Analyst Rules (`IF - THEN`)
1. **IF** `is_high_risk_type > 0.50 AND oldbalanceOrg > 31,329.31 AND oldbalanceOrg > 113,269.55 AND amount > 113,251.03` **THEN** *HIGH RISK -> Review / Block* (Train weighted fraud share = `96.1%`, leaf sample count = `12,027`).
2. **IF** `is_high_risk_type > 0.50 AND oldbalanceOrg <= 31,329.31 AND amount <= 31,078.92 AND oldbalanceOrg > 118.50` **THEN** *HIGH RISK -> Review / Block* (Train weighted fraud share = `89.8%`, leaf sample count = `3,599`).
3. **IF** `is_high_risk_type > 0.50 AND oldbalanceOrg > 31,329.31 AND oldbalanceOrg <= 113,269.55 AND amount <= 112,677.62` **THEN** *HIGH RISK -> Review / Block* (Train weighted fraud share = `87.4%`, leaf sample count = `7,152`).

## 2. Analytical Expected-Cost Decision Tree & Breakeven Thresholds
For a single transaction of amount $A$ and calibrated fraud probability $p$, assuming review cost `\$4`, chargeback fee `\$25`, false-decline friction `\$15`, and 100% analyst catch rate:
- **Auto-Approve Expected Cost:** $p \cdot (A + 25)$
- **Manual Review Cost:** $4$
- **Auto-Block Expected Cost:** $(1 - p) \cdot 15$

Equating branches yields two closed-form breakeven thresholds:
- **Review becomes cheaper than Approve when:** $p > \frac{4}{A + 25}$
- **Auto-Block becomes cheaper than Manual Review when:** $(1 - p) \cdot 15 < 4 \iff p > \frac{11}{15} = \frac{11}{15} \approx 0.7333$ *(independent of $A$ when analyst catch rate = 100%!)*.

| Order Amount $A$ | Breakeven $p^*$ (Approve vs. Review) | Breakeven $p^{**}$ (Review vs. Block) |
| ---: | ---: | ---: |
| $100 | 3.2000% (`0.032000`) | 73.33% (`11/15`) |
| $1,000 | 0.3902% (`0.003902`) | 73.33% (`11/15`) |
| $10,000 | 0.0399% (`0.000399`) | 73.33% (`11/15`) |
| $100,000 | 0.0040% (`0.000040`) | 73.33% (`11/15`) |
| $441,423 | 0.0009% (`0.000009`) | 73.33% (`11/15`) |

### Why Single Global Thresholds Approximate Amount-Dependent Rules
A single probability cutoff $\tau_{\text{review}}$ treats a `\$50` order and a `\$500,000` order identically, whereas the true cost-optimal boundary $p > 4/(A+25)$ drops sharply as $A$ rises (`3.2%` at `\$100` vs. `0.0009%` at median PaySim fraud `\$441k`). Under a fixed `5%` analyst queue capacity, ranking queued cases by Expected Dollar Exposure ($p \times A$) and adopting **amount-tiered review thresholds** is recommended as the next policy iteration beyond flat $\tau_{\text{review}}$.
