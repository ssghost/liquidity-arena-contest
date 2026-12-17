import glob
import json
import os
import matplotlib.pyplot as plt

# 權重設定（與 plot_ttl.py 一致）
W_PNL = 0.4
W_WR = 0.3
W_MDD = 0.3

data_dir = "../liquidity-arena-article/Directional_bias"
json_files = glob.glob(os.path.join(data_dir, "bias_*_summary.json"))

records = []
for path in json_files:
    if "bias_neg050" in os.path.basename(path):
        continue
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    records.append({
        "thresh": d["directional_bias_threshold"],
        "pnl": d["net_pnl_usd"],
        "mdd": d["max_drawdown_pct"],
        "wr": d["win_rate_pct"],
    })

records.sort(key=lambda x: x["thresh"])

threshs = [r["thresh"] for r in records]
pnls = [r["pnl"] for r in records]
mdds = [r["mdd"] for r in records]
wrs = [r["wr"] for r in records]

def min_max_norm(values):
    v_min, v_max = min(values), max(values)
    if v_max == v_min:
        return [0.0 for _ in values]
    return [(v - v_min) / (v_max - v_min) for v in values]

norm_pnls = min_max_norm(pnls)
norm_wrs = min_max_norm(wrs)
norm_mdds = min_max_norm(mdds)

scores = [
    W_PNL * p + W_WR * w - W_MDD * m
    for p, w, m in zip(norm_pnls, norm_wrs, norm_mdds)
]

fig, axes = plt.subplots(4, 1, figsize=(10, 10.5), sharex=True)
fig.suptitle("Sensitivity Analysis: directional_bias_threshold", fontsize=14, fontweight="bold")

# 1. Net PnL (USD)
axes[0].plot(threshs, pnls, marker="o", color="#1f77b4", linewidth=2)
axes[0].axhline(75.18, color="gray", linestyle="--", linewidth=1, label="Control (-0.20): +75.18")
axes[0].axvline(-0.20, color="#d62728", linestyle=":", linewidth=1.2, label="Control Threshold (-0.20)")
axes[0].set_ylabel("Net PnL (USD)")
axes[0].grid(True, alpha=0.3)
axes[0].legend(loc="upper right")
for x, y in zip(threshs, pnls):
    axes[0].annotate(f"{y:+.2f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)

# 2. Max Drawdown (%)
axes[1].plot(threshs, mdds, marker="s", color="#d62728", linewidth=2)
axes[1].axhline(5.91, color="gray", linestyle="--", linewidth=1, label="Control (-0.20): 5.91%")
axes[1].axvline(-0.20, color="#d62728", linestyle=":", linewidth=1.2)
axes[1].set_ylabel("Max Drawdown (%)")
axes[1].grid(True, alpha=0.3)
axes[1].legend(loc="upper right")
for x, y in zip(threshs, mdds):
    axes[1].annotate(f"{y:.2f}%", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)

# 3. Win Rate (%)
axes[2].plot(threshs, wrs, marker="^", color="#2ca02c", linewidth=2)
axes[2].axhline(48.15, color="gray", linestyle="--", linewidth=1, label="Control (-0.20): 48.15%")
axes[2].axvline(-0.20, color="#d62728", linestyle=":", linewidth=1.2)
axes[2].set_ylabel("Win Rate (%)")
axes[2].grid(True, alpha=0.3)
axes[2].legend(loc="lower left")
for x, y in zip(threshs, wrs):
    axes[2].annotate(f"{y:.2f}%", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)

# 4. Composite Normalized Score
axes[3].plot(threshs, scores, marker="D", color="#9467bd", linewidth=2, label=f"Score ({W_PNL}·PnL + {W_WR}·WR - {W_MDD}·MDD)")
axes[3].axvline(-0.20, color="#d62728", linestyle=":", linewidth=1.2)
best_score = max(scores)
best_threshs = [x for x, s in zip(threshs, scores) if abs(s - best_score) < 1e-9]
best_scores = [s for s in scores if abs(s - best_score) < 1e-9]
axes[3].scatter(best_threshs, best_scores, color="#ff7f0e", s=90, zorder=5, label=f"Peak: {best_threshs} ({best_score:.3f})")
axes[3].set_ylabel("Composite Score")
axes[3].set_xlabel("directional_bias_threshold")
axes[3].set_xticks(threshs)
axes[3].grid(True, alpha=0.3)
axes[3].legend(loc="lower left")
for x, y in zip(threshs, scores):
    axes[3].annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)

plt.tight_layout()

repo_out = "images/directional_bias_sensitivity.png"
article_out = os.path.join(data_dir, "directional_bias_sensitivity.png")
os.makedirs("images", exist_ok=True)
plt.savefig(repo_out, dpi=150)
plt.savefig(article_out, dpi=150)
print(f"Saved: {repo_out}")
print(f"Saved: {article_out}")