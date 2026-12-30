"""Draws the charts of the report from the result files in the repository.

Usage: python make_figures.py PATH_TO_REPO [OUTPUT_FOLDER]
"""
import csv, json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, PercentFormatter

HERE = Path(__file__).resolve().parent
REP = Path(sys.argv[1]) / "reports"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parent
load = lambda n: json.loads((REP / n).read_text(encoding="utf-8"))
NAVY, RED, AMBER, TEAL, GREY, LIGHT, INK = "#1F4E79", "#C1272D", "#E09F3E", "#2A8C82", "#8B95A1", "#D5DBE1", "#27303A"
W = 6.3
plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GREY, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "axes.grid": False,
    "grid.color": "#E6EAEE", "grid.linewidth": .6, "axes.axisbelow": True, "pdf.fonttype": 42,
    "lines.linewidth": 1.5, "figure.constrained_layout.use": True})

def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf"); fig.savefig(f"/tmp/{name}.png", dpi=130); plt.close(fig)

def rows(name):
    with open(HERE / name) as f: return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]

# 1 Imbalance and exposure -------------------------------------------------------------------------
facts = load("eda_findings_facts.json")["by_type"]
fig, ax = plt.subplots(1, 2, figsize=(W, 2.15), width_ratios=[1, 1.35])
names = ["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"]
rate = [100 * facts[n]["fraud"] / facts[n]["tx"] for n in names]
ax[0].barh(names[::-1], rate[::-1], color=[LIGHT] * 3 + [RED, RED], height=.62)
for i, n in enumerate(names[::-1]):
    r = rate[::-1][i]
    ax[0].text(r + .015, i, f"{r:.3f}%  ({facts[n]['fraud']:,} frauds)" if r else "no fraud", va="center", fontsize=7.2)
ax[0].set(xlim=(0, 1.35), title="(a) Fraud rate by payment type", xlabel="Fraud rate (%)"); ax[0].tick_params(axis="y", length=0)
h = rows("paysim_amount_hist.csv"); x = np.array([10 ** (r["bin"] / 5) for r in h])
for key, c, lab in (("legit", GREY, "Legitimate"), ("fraud", RED, "Fraud")):
    y = np.array([r[key] for r in h]); y = 100 * y / y.sum()
    ax[1].stairs(y[:-1], x, color=c, fill=True, alpha=.38); ax[1].stairs(y[:-1], x, color=c, lw=1.3, label=lab)
for v, c, t, ha, k in ((74_685, GREY, "median\nUSD 74,685", "right", .88), (441_423, RED, "median\nUSD 441,423", "left", 1.12)):
    ax[1].axvline(v, color=c, lw=.9, ls="--"); ax[1].text(v * k, 14.6, t, ha=ha, va="top", fontsize=7, color=INK)
ax[1].set(xscale="log", xlim=(30, 5e7), ylim=(0, 15), title="(b) Payment amount", xlabel="Amount (USD, log scale)", ylabel="Share of class (%)")
ax[1].legend(loc="upper left"); save(fig, "eda_exposure")

# 2 Time --------------------------------------------------------------------------------------------
t = rows("paysim_hourly.csv"); s = np.array([r["step"] for r in t]); n = np.array([r["payments"] for r in t]); f = np.array([r["frauds"] for r in t])
def roll(v, k=24): return np.convolve(v, np.ones(k) / k, "valid")
fig = plt.figure(figsize=(W, 3.0)); gs = fig.add_gridspec(2, 2, width_ratios=[2.4, 1])
a, b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]); c, d = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
bands = [(1, 280, "Train", "#EEF2F6"), (281, 340, "Val.", "#DCE6F0"), (341, 400, "Test", "#C8D8E8"), (401, 743, "Out-of-time (OOT)", "#FBF1E0")]
for q in (a, b):
    for lo, hi, lab, col in bands: q.axvspan(lo, hi + 1, color=col, lw=0)
    q.set_xlim(1, 743)
top = 29.5
for lo, hi, lab, col in bands: a.text((lo + hi) / 2, top - .6, lab, ha="center", va="top", fontsize=7.2)
a.plot(s[23:], roll(n) / 1e3, color=NAVY); a.set(ylim=(0, top), title="(a) Payments per hour, 24 h mean", ylabel="Thousand"); a.tick_params(labelbottom=False)
b.plot(s[23:], roll(f), color=RED); b.set(ylim=(0, 18), title="(b) Frauds per hour, 24 h mean", ylabel="Frauds", xlabel="Hour of the simulation (step)")
hour = (s % 24).astype(int); hn = np.bincount(hour, n); hf = np.bincount(hour, f)
c.bar(range(24), hn / 1e3, color=NAVY, width=.8); c.set(title="(c) Payments by hour of day", ylabel="Thousand"); c.tick_params(labelbottom=False)
d.bar(range(24), hf, color=RED, width=.8); d.set(title="(d) Frauds by hour of day", ylabel="Frauds", xlabel="Hour of day")
for q in (c, d): q.set_xticks([0, 6, 12, 18, 23])
save(fig, "eda_time")
night = hour < 6; print("night share pay/fraud", n[night].sum() / n.sum(), f[night].sum() / f.sum(), "minmax", hf.min(), hf.max())

# 3 Signals -------------------------------------------------------------------------------------------
S = load("eda_summary.json")["stage4_bivariate_interactions"]
L = {(r["feature"], r["subgroup"]): r for r in S["bivariate_risk_lift"]}
want = [("failed_attempts_bucket", ">=4", "Failed attempts: 4 or more"), ("failed_attempts_bucket", "2-3", "Failed attempts: 2 to 3"),
        ("ip_billing_mismatch", "1_mismatch", "IP country differs from billing"), ("is_new_device", "1_new_device", "New device"),
        ("browser_family", "Other_Headless", "Unusual or headless browser"), ("account_age_bucket", "7-30d", "Account age 7 to 30 days"),
        ("shipping_billing_mismatch", "1_mismatch", "Shipping differs from billing"), ("is_new_device", "0_known_device", "Known device")]
fig, ax = plt.subplots(1, 2, figsize=(W, 2.35), width_ratios=[1.12, 1])
for i, (fe, su, lab) in enumerate(want[::-1]):
    r = L[(fe, su)]; v = r["risk_lift"]
    ax[0].plot([1, v], [i, i], color=RED if v > 1 else GREY, lw=2.2, solid_capstyle="round"); ax[0].plot(v, i, "o", ms=5, color=RED if v > 1 else GREY)
    ax[0].text(v * (1.18 if v > 1 else .84), i, f"{v:.1f}×", va="center", ha="left" if v > 1 else "right", fontsize=7.4)
ax[0].axvline(1, color=INK, lw=.8); ax[0].set(yticks=range(len(want)), yticklabels=[w[2] for w in want[::-1]], xscale="log", xlim=(.17, 260), title="(a) Lift of single signals", xlabel="Fraud rate ÷ average rate (log scale)")
ax[0].set_xticks([1, 10, 100], ["1", "10", "100"]); ax[0].tick_params(axis="y", length=0)
H = S["interaction_lifts"]["amount_x_failed_attempts"]; cols = ["0", "1", "2-3", ">=4"]; rr = [">500k", "100k-500k", "10k-100k", "<=10k"]
M = np.array([[H[k][r] for k in cols] for r in rr])
from matplotlib.colors import LinearSegmentedColormap
cm = LinearSegmentedColormap.from_list("r", ["#FBF6F4", "#E9A59A", RED, "#6E1118"])
ax[1].imshow(np.log10(M), cmap=cm, aspect="auto", vmin=-1, vmax=2.8)
for i in range(4):
    for j in range(4): ax[1].text(j, i, f"{M[i, j]:.1f}×" if M[i, j] >= 1 else f"{M[i, j]:.2f}×", ha="center", va="center", fontsize=8, color="white" if M[i, j] > 8 else INK)
ax[1].set(xticks=range(4), xticklabels=["0", "1", "2 to 3", "4 or more"], yticks=range(4), yticklabels=["over 500k", "100k to 500k", "10k to 100k", "up to 10k"], xlabel="Failed attempts in 24 h", ylabel="Amount (USD)", title="(b) Two signals together: lift")
ax[1].tick_params(length=0); [sp.set_visible(False) for sp in ax[1].spines.values()]; save(fig, "eda_signals")

# 4 Models ----------------------------------------------------------------------------------------------
B = load("benchmark_replay_v3.json")["models"]; order = [k for k in B if k != "dt_shallow"]
order.sort(key=lambda k: B[k]["test"]["ap"]); print(order)
nm = lambda k: "Blend (deployed)" if "blend" in k else B[k]["label"].replace(", focal loss", "")
fig, ax = plt.subplots(1, 2, figsize=(W, 2.05), sharey=True)
for i, k in enumerate(order):
    dep = "blend" in k; q = B[k]["test"]; col = NAVY if dep else GREY
    ax[0].plot(q["ci95"], [i, i], color=col, lw=2); ax[0].plot(q["ap"], i, "o", color=col, ms=5.5)
    ax[0].text(q["ci95"][0] - .01, i, f"{q['ap']:.3f}", ha="right", va="center", fontsize=7.5, weight="bold" if dep else "normal")
    for sp, mk, cc, lab in (("val", "s", AMBER, "Validation"), ("test", "o", NAVY, "Test"), ("oot", "^", RED, "OOT")):
        ax[1].plot(B[k][sp]["total_cost_usd"] / 1e3, i, mk, color=cc, ms=5, label=lab if i == 0 else None)
ax[0].set(yticks=range(len(order)), yticklabels=[nm(k) for k in order], xlim=(.5, 1), title="(a) Average precision, test (95% interval)", xlabel="Average precision", ylim=(-.6, len(order) - .4))
ax[1].set(xscale="log", title="(b) Business cost", xlabel="Thousand USD (log scale)", xlim=(30, 2e4)); ax[1].legend(loc="upper right", handletextpad=.1)
ax[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
for q in ax: q.grid(axis="x"); q.tick_params(axis="y", length=0)
save(fig, "model_comparison")

# 5 Ablation ----------------------------------------------------------------------------------------------
A = load("ablation_v3.json")["configurations"]
lab = {"C_full": "All 49 features", "A_paysim_only": "PaySim only (16)", "D_full_no_balance": "All without balances (45)", "B_synthetic_only": "Synthetic only (33)", "E_paysim_no_balance": "PaySim without balances (12)"}
fig, ax = plt.subplots(figsize=(W * .8, 1.65))
for i, k in enumerate(list(lab)[::-1]):
    ax.barh(i, A[k]["test_ap"], xerr=A[k]["test_ap_sd"], color=NAVY if k == "C_full" else (TEAL if "D_" in k else "#AEB8C2"), height=.62, error_kw=dict(lw=.9, ecolor=INK))
    ax.text(A[k]["test_ap"] + A[k]["test_ap_sd"] + .012, i, f"{A[k]['test_ap']:.3f}", va="center", fontsize=7.6)
ax.set(yticks=range(5), yticklabels=list(lab.values())[::-1], xlim=(0, 1.02), xlabel="Average precision on test (mean ± s.d. of five training samples)"); ax.tick_params(axis="y", length=0); save(fig, "ablation")

# 6 SHAP ----------------------------------------------------------------------------------------------------
P = load("blend_shap_v3.json"); G = {"amount": "Amount", "type": "Payment type", "balance": "Sender balance", "device": "Device history", "hour": "Time of day", "velocity": "Payment pace", "customer": "Customer history", "dest": "Recipient profile", "failed": "Failed attempts"}
fig, ax = plt.subplots(1, 2, figsize=(W, 2.45))
fr, le = P["samples"]["fraud"]["mean_abs"], P["samples"]["legitimate sent to review"]["mean_abs"]
top = sorted(G, key=lambda g: fr[g])
for i, g in enumerate(top):
    ax[0].barh(i + .19, fr[g], height=.36, color=RED, label="Fraud" if i == 0 else None); ax[0].barh(i - .19, le[g], height=.36, color=GREY, label="Legitimate, reviewed" if i == 0 else None)
ax[0].set(yticks=range(len(top)), yticklabels=[G[g] for g in top], title="(a) Mean |contribution|, 400 payments each", xlabel="Log-odds"); ax[0].legend(loc="lower right"); ax[0].tick_params(axis="y", length=0)
case = P["cases"]["Fraud caught by auto-block"]; con = case["contributions"]; big = sorted(con, key=lambda g: -abs(con[g]))[:7]
steps = [("Typical payment", None)] + [(G[g], con[g]) for g in big] + [("Other signals", sum(v for g, v in con.items() if g not in big))]
cur = case["base_log_odds"]
for i, (l, v) in enumerate(steps):
    y = len(steps) - i
    if v is None: ax[1].plot(cur, y, "o", color=GREY, ms=5); ax[1].text(cur + .8, y, f"{cur:.1f}", va="center", fontsize=7.2); continue
    ax[1].barh(y, v, left=cur, color=RED if v > 0 else TEAL, height=.62); ax[1].text(max(cur, cur + v) + .4, y, f"{v:+.1f}", va="center", fontsize=7.2); cur += v
ax[1].plot(cur, 0, "o", color=RED, ms=6); ax[1].text(cur - .8, 0, f"score {cur:.1f}", va="center", ha="right", fontsize=7.4, weight="bold")
print("case", case["amount"], case["type"], case["calibrated_score"], cur, case["score_log_odds"])
ax[1].set(yticks=range(len(steps), -1, -1), yticklabels=[l for l, _ in steps] + ["This payment"], xlim=(-15, 19), title="(b) A blocked transfer, USD 362,673", xlabel="Log-odds of fraud"); ax[1].tick_params(axis="y", length=0); save(fig, "shap")

# 7 Block threshold --------------------------------------------------------------------------------------------
C = load("cost_one_way_v3.json"); T = load("threshold_exchange_v3.json")
fig, ax = plt.subplots(1, 2, figsize=(W, 2.2))
cb = [r for r in C["before_after"] if r["false_decline_cost"] == 15]; print([(r["analyst_catch_rate"], r["before"]["test"]["total_cost_usd"], r["after"]["test"]["total_cost_usd"]) for r in cb])
cb = sorted(cb, key=lambda r: -r["analyst_catch_rate"])[:3]; xs = np.arange(len(cb))
for off, key, col, l in ((-.2, "before", GREY, "Block from 70%"), (.2, "after", NAVY, "Block from 2%")):
    v = [r[key]["test"]["total_cost_usd"] / 1e6 for r in cb]; ax[0].bar(xs + off, v, .38, color=col, label=l)
    for a_, b_ in zip(xs + off, v): ax[0].text(a_, b_ * 1.1, f"{b_:.2f}" if b_ > .1 else f"{b_:.3f}", ha="center", fontsize=7.4)
ax[0].set(yscale="log", ylim=(.02, 25), xticks=xs, xticklabels=[f"{100 * r['analyst_catch_rate']:.0f}%" for r in cb], xlabel="Share of reviewed fraud that analysts catch", ylabel="Test cost (million USD)", title="(a) Cost when analysts are not perfect"); ax[0].legend(loc="upper left"); ax[0].tick_params(axis="x", length=0)
ax[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
vr = sorted((float(k), v) for k, v in T["validation_worst_ratio"].items())
ax[1].plot([100 * k for k, _ in vr], [v for _, v in vr], color=NAVY)
for th, col, l, dx, dy, ha in ((.02, NAVY, "2%, deployed: 2.3×", 1.1, .72, "center"), (.5, GREY, "50%: 28×", .8, 1.0, "right"), (.7, GREY, "70%: 43×", .8, 1.0, "right")):
    v = min(vr, key=lambda q: abs(q[0] - th))[1]; ax[1].plot(100 * th, v, "o", color=col, ms=6); ax[1].text(100 * th * dx, v * dy, l, ha=ha, va="center", fontsize=7.4)
ax[1].set(xscale="log", yscale="log", ylim=(1, 90), xlabel="Block threshold (%, log scale)", ylabel="Worst loss ÷ best loss", title="(b) Worst case over exchange rates, validation"); ax[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax[1].grid(axis="y"); save(fig, "block_threshold")

# 8 Daily result --------------------------------------------------------------------------------------------------
D = T["walk_forward"]["days"]; dd = [r["day"] for r in D]
fig, ax = plt.subplots(1, 3, figsize=(W, 2.15), width_ratios=[1, 1.15, 1])
ax[0].step(dd, [100 * r["threshold"] for r in D], where="mid", color=TEAL, lw=1.6, label="Adaptive"); ax[0].axhline(2, color=NAVY, lw=1.3, label="Fixed 2%")
ax[0].set(yscale="log", ylim=(.1, 12), xlabel="Day of the simulation", ylabel="% (log scale)", title="(a) Block threshold"); ax[0].set_yticks([.2, .5, 1, 2, 3, 10]); ax[0].minorticks_off()
ax[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax[0].legend(loc="upper right")
for key, col, l in (("previous_usd_left", GREY, "Fixed 70%"), ("fixed_usd_left", NAVY, "Fixed 2%"), ("fraud_usd_left", TEAL, "Adaptive")):
    ax[1].plot(dd, [r[key] / 1e6 for r in D], "-o", ms=2.5, color=col, label=l)
ax[1].set(yscale="log", ylim=(.05, 150), xlabel="Day of the simulation", ylabel="Million USD (log scale)", title="(b) Fraud not blocked"); ax[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax[1].legend(loc="upper center", ncols=2, columnspacing=.8, handlelength=1.4)
ax[2].plot(dd, [r["fixed_wrong_blocks"] for r in D], "-o", ms=2.5, color=NAVY, label="Fixed 2%"); ax[2].plot(dd, [r["wrong_blocks"] for r in D], "-o", ms=2.5, color=TEAL, label="Adaptive")
ax[2].set(ylim=(0, 260), xlabel="Day of the simulation", ylabel="Customers", title="(c) Legitimate, blocked"); ax[2].legend(loc="upper right")
for q in ax: q.set_xticks(range(15, 32, 4)); q.grid(axis="y")
print("sum", sum(r["previous_usd_left"] for r in D), sum(r["fixed_usd_left"] for r in D), sum(r["fraud_usd_left"] for r in D), sum(r["fixed_wrong_blocks"] for r in D), sum(r["wrong_blocks"] for r in D)); save(fig, "daily_threshold")

# 9 Staffing --------------------------------------------------------------------------------------------------------
O = load("ops_capacity_v3.json")["capacity_curve"]
net = lambda r: r["net_usd_saved"] / 1e6
fig, ax = plt.subplots(1, 2, figsize=(W, 2.0))
for key, col, l in (("prob", NAVY, "Highest probability first"), ("fifo", GREY, "First in, first out")):
    q = O[key]; ax[0].plot([r["n_analysts"] for r in q], [net(r) for r in q], color=col, label=l)
    ax[1].plot([r["n_analysts"] for r in q], [100 * r["sla_breach_rate"] for r in q], color=col)
    best = max(q, key=net); print("staffing", key, best["n_analysts"], net(best), best["sla_breach_rate"], "at 13:", net(q[13]))
r = O["fifo"][27]
for q, v, off in ((ax[0], net(r), (-4, 6)), (ax[1], 100 * r["sla_breach_rate"], (3, 6))):
    q.plot(27, v, "o", color=RED, ms=5, zorder=5); q.annotate("27", (27, v), xytext=off, textcoords="offset points", fontsize=7.8, weight="bold")
ax[0].set(xlabel="Analysts per hour", ylabel="Million USD", title="(a) Net savings, validation", ylim=(0, 1.3)); ax[0].legend(loc="lower right")
ax[1].set(xlabel="Analysts per hour", ylabel="% of cases", title="(b) Cases waiting over four hours", ylim=(-3, 105))
for q in ax: q.grid(axis="y")
save(fig, "staffing")

# 10 Monitoring ----------------------------------------------------------------------------------------------------------
Wn = load("monitoring/oot_windows.json"); w = Wn["windows"]
fig, ax = plt.subplots(1, 2, figsize=(W, 2.45), width_ratios=[1.12, 1], sharey=False)
r_ = [(i + 1, q["rolling_performance"]) for i, q in enumerate(w) if q["rolling_performance"]]; dx = [i for i, _ in r_]
ap = [q["adjusted_average_precision"] for _, q in r_]; up = [q["upper_95"] for _, q in r_]
ax[0].plot(dx, up, "--", color=NAVY, lw=1, label="95% upper bound"); ax[0].plot(dx, ap, "-o", ms=3.2, color=NAVY, label="Rolling AP"); fl = .95 * Wn["validation_baseline_ap"]
ax[0].axhline(fl, color=RED, lw=1, ls=":"); ax[0].text(1, fl - .003, f"floor {fl:.3f}", color=RED, fontsize=7.3, va="top")
LC = {"healthy": TEAL, "info": "#AEB8C2", "investigate": RED}
for i, q in enumerate(w): ax[0].scatter(i + 1, .8435, marker="s", s=62, color=LC[q["level"]], lw=0)
for (k, col), xx in zip(LC.items(), (1, 5.2, 8.4)): ax[0].scatter(xx, .831, marker="s", s=18, color=col, lw=0); ax[0].text(xx + .4, .831, k, fontsize=7, va="center")
ax[0].set(ylim=(.824, .985), xlim=(.4, 15.6), xticks=range(1, 16, 2), xlabel="Out-of-time day", ylabel="AP at equal fraud rate", title="(a) Ranking quality and daily alert level"); ax[0].legend(loc="upper left", ncols=2)
dr = Wn["adaptive_fraud_drill"]; se = [("No change", dr["no_change"], GREY)] + [(f"{l} of the amount", dr["amount_share"][k], c) for k, l, c in (("0.5", "50%", NAVY), ("0.25", "25%", AMBER), ("0.1", "10%", RED))]
for l, q, col in se:
    pts = [(j + 1, z["rolling"]["adjusted_average_precision"]) for j, z in enumerate(q["windows"]) if z.get("rolling")]
    ax[1].plot(*zip(*pts), "-o", ms=2.8, color=col, label=l)
ax[1].axhline(fl, color=RED, lw=1, ls=":"); st = 1 + (dr["start_step"] - 401) / 24; ax[1].axvline(st, color=INK, lw=.7); ax[1].text(st - .2, .62, "fraudsters\nadapt", ha="right", fontsize=7.4)
ax[1].set(ylim=(0, 1.02), xlabel="Out-of-time day", title="(b) Drill: frauds move smaller amounts", xticks=range(1, 16, 2)); ax[1].legend(loc="lower left"); save(fig, "monitoring")
