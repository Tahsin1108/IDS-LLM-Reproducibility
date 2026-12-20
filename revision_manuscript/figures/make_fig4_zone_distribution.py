"""Draw Fig. 4 of the revised manuscript: response-zone distribution of all test events, raw vs calibrated confidence.

Input : phase6_risk_policy/results/table_sensitivity_zone_distribution.csv (baseline policy rows)
Output: fig4_zone_distribution.png (300 dpi) and .pdf

usage (from the repository root):
    python revision_manuscript/figures/make_fig4_zone_distribution.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
ZONE_CSV = ROOT / "phase6_risk_policy" / "results" / "table_sensitivity_zone_distribution.csv"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

# ---------- Fig. 4: response-zone distribution under the study policy, raw vs calibrated ----------
z = pd.read_csv(ZONE_CSV)
z = z[z.Scenario.str.startswith("Baseline")]
zones = ["Monitor", "Alert", "Block", "Isolation", "Critical Escalation"]
colors = ["#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]  # validated ordinal ramp (light -> dark)
sets = [("CIC-IDS2017 Protocol B", "CIC-IDS2017\n(leakage-controlled)"),
        ("UNSW-NB15 official", "UNSW-NB15\n(official)"),
        ("UNSW-NB15 conservative", "UNSW-NB15\n(conservative)")]
rows, labels = [], []
for key, lab in sets:
    for conf in ["raw", "calibrated"]:
        r = z[(z.Dataset == key) & (z.Confidence == conf)].set_index("Zone")["Share of events"].reindex(zones).fillna(0)
        assert abs(r.sum() - 1) < 1e-6, (key, conf, r.sum())
        rows.append(r.values); labels.append(f"{lab}  {conf}" if False else (lab if conf == "raw" else "") )
rows = np.array(rows)
ypos = []
y = 0
for g in range(3):
    ypos += [y, y + 0.9]; y += 2.6
ypos = np.array(ypos)

fig, ax = plt.subplots(figsize=(9.0, 4.6))
left = np.zeros(len(rows))
for zi, (zn, c) in enumerate(zip(zones, colors)):
    w = rows[:, zi] * 100
    ax.barh(ypos, w, left=left, height=0.8, color=c, edgecolor="white", linewidth=2, label=zn)
    for yy, ll, ww in zip(ypos, left, w):
        if ww >= 6:
            ax.text(ll + ww / 2, yy, f"{ww:.1f}%", ha="center", va="center", fontsize=8.5,
                    color="black" if zi == 0 else "white")
    left += w
ax.set_yticks(ypos)
ax.set_yticklabels(["raw", "calibrated"] * 3, fontsize=9)
for g, (_, lab) in enumerate(sets):
    ax.text(-15, ypos[2 * g] + 0.45, lab, ha="right", va="center", fontsize=9.5, fontweight="bold", transform=ax.transData)
ax.set_xlim(0, 100); ax.invert_yaxis()
ax.set_xlabel("Share of test events (%)")
ax.tick_params(axis="y", length=0, pad=4)
ax.spines["left"].set_visible(False)
ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=9, handlelength=1.2)
fig.subplots_adjust(left=0.33, right=0.98, top=0.86, bottom=0.12)
fig.savefig(f"{OUT}/fig4_zone_distribution.png", dpi=300); fig.savefig(f"{OUT}/fig4_zone_distribution.pdf")
plt.close(fig)
print(pd.DataFrame(rows * 100, columns=zones, index=[f"{s[0]} {c}" for s in sets for c in ("raw", "cal")]).round(1).to_string())
