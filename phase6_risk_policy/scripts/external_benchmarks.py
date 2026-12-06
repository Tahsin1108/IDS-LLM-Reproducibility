"""
Phase 6 (Reviewer 1, point 6): compare the study's stage severities and zone
thresholds with external, practitioner-set references. The study's policy is
not changed.

1. Practitioner rule severities. Elastic prebuilt detection rules (risk_score
   0-100) and Sigma community rules (level) are grouped by their MITRE ATT&CK
   tactic tags, and the tactics by the study's stages. Sigma levels use Elastic's
   default risk scores (low 21, medium 47, high 73, critical 99); informational
   rules are left out because they do not raise alerts. Scores are divided by
   10 to match the study's 0-10 scale.
2. Industry severity bands on a 0-10 scale: CVSS v3.x qualitative ratings
   (FIRST; NVD) and Elastic's default risk-score ranges.
3. The two independent raters' severity ratings (Phase 6 survey).

Usage: python external_benchmarks.py <elastic detection-rules dir> <sigma dir> <raters dir> <out_dir>
   or: python external_benchmarks.py <rule_severity_by_tactic_long.csv.gz> - <raters dir> <out_dir>
"""
import glob
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import kendalltau, spearmanr

STAGES = ["Reconnaissance", "Credential Access", "Exploitation", "Impact / Availability",
          "Command and Control", "Advanced Intrusion"]
STUDY = {"Reconnaissance": 3.0, "Credential Access": 6.0, "Exploitation": 6.5, "Impact / Availability": 7.0,
         "Command and Control": 8.0, "Advanced Intrusion": 8.5}
TACTIC_TO_STAGE = {
    "reconnaissance": "Reconnaissance", "discovery": "Reconnaissance", "credential-access": "Credential Access",
    "initial-access": "Exploitation", "execution": "Exploitation", "impact": "Impact / Availability",
    "command-and-control": "Command and Control", "persistence": "Advanced Intrusion",
    "lateral-movement": "Advanced Intrusion", "exfiltration": "Advanced Intrusion", "collection": "Advanced Intrusion"}
TACTIC_ID = {"TA0043": "reconnaissance", "TA0007": "discovery", "TA0006": "credential-access",
             "TA0001": "initial-access", "TA0002": "execution", "TA0040": "impact", "TA0011": "command-and-control",
             "TA0003": "persistence", "TA0008": "lateral-movement", "TA0010": "exfiltration", "TA0009": "collection"}
SIGMA_LEVEL = {"low": 21, "medium": 47, "high": 73, "critical": 99}

# zone boundaries on a 0-10 scale
STUDY_ZONES = [("Monitor", 0, 2.0), ("Alert", 2.0, 5.0), ("Block", 5.0, 7.0), ("Isolation", 7.0, 8.5),
               ("Critical escalation", 8.5, 10.0)]
CVSS = [("None", 0, 0.1), ("Low", 0.1, 4.0), ("Medium", 4.0, 7.0), ("High", 7.0, 9.0), ("Critical", 9.0, 10.0)]
ELASTIC = [("Low", 0, 2.2), ("Medium", 2.2, 4.8), ("High", 4.8, 7.4), ("Critical", 7.4, 10.0)]


def elastic_rules(root):
    out = []
    for f in sorted(glob.glob(str(Path(root) / "rules" / "**" / "*.toml"), recursive=True)):
        if "_deprecated" in f:
            continue
        try:
            r = tomllib.load(open(f, "rb"))["rule"]
        except Exception:
            continue
        if r.get("risk_score") is None:
            continue
        tactics = {TACTIC_ID.get(th.get("tactic", {}).get("id")) for th in (r.get("threat") or [])}
        for t in tactics - {None}:
            out.append({"source": "Elastic", "rule": Path(f).stem, "tactic": t, "score": r["risk_score"] / 10})
    return out


def sigma_rules(root):
    out = []
    for f in sorted(glob.glob(str(Path(root) / "rules" / "**" / "*.yml"), recursive=True)):
        try:
            r = yaml.safe_load(open(f, encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(r, dict) or r.get("level") not in SIGMA_LEVEL or r.get("status") == "deprecated":
            continue
        tactics = {str(t)[7:] for t in (r.get("tags") or []) if str(t).startswith("attack.")} & set(TACTIC_TO_STAGE)
        for t in tactics:
            out.append({"source": "Sigma", "rule": Path(f).stem, "tactic": t, "score": SIGMA_LEVEL[r["level"]] / 10})
    return out


def boot_ci(x, B=2000, seed=42):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    m = rng.choice(x, size=(B, len(x))).mean(1)
    return np.percentile(m, [2.5, 97.5])


def main(elastic_dir, sigma_dir, raters_dir, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if str(elastic_dir).endswith(".csv.gz"):          # re-run from the committed extract
        r = pd.read_csv(elastic_dir)
    else:                                             # build the extract from the pinned rule repositories
        r = pd.DataFrame(elastic_rules(elastic_dir) + sigma_rules(sigma_dir))
        r["stage"] = r.tactic.map(TACTIC_TO_STAGE)
        r.to_csv(out / "rule_severity_by_tactic_long.csv.gz", index=False, compression="gzip")

    tac = (r.groupby(["source", "tactic"]).score.agg(["count", "mean", "median"]).round(2)
           .unstack(0).swaplevel(axis=1).sort_index(axis=1))
    tac.to_csv(out / "table_rule_severity_by_tactic.csv")

    raters = [json.load(open(p, encoding="utf-8")) for p in sorted(Path(raters_dir).glob("rater_*.json"))]
    rows = []
    for s in STAGES:
        row = {"Stage": s, "Study severity": STUDY[s]}
        for src in ("Elastic", "Sigma"):
            x = r[(r.source == src) & (r.stage == s)].score.drop_duplicates() if False else \
                r[(r.source == src) & (r.stage == s)].drop_duplicates(["rule"]).score
            lo, hi = boot_ci(x)
            row[f"{src} rules"] = len(x)
            row[f"{src} mean [95% CI]"] = f"{x.mean():.2f} [{lo:.2f}, {hi:.2f}]"
            row[f"{src} mean"] = round(x.mean(), 2)
        both = r[r.stage == s].drop_duplicates(["source", "rule"]).score
        row["All rules mean"] = round(both.mean(), 2)
        for i, rt in enumerate(raters):
            row[f"Rater {chr(65 + i)}"] = rt["stage_severity"][s]
        row["Raters mean"] = round(np.mean([rt["stage_severity"][s] for rt in raters]), 2) if raters else np.nan
        rows.append(row)
    st = pd.DataFrame(rows)
    st.to_csv(out / "table_stage_severity_benchmarks.csv", index=False)

    corr = []
    for col in ["Elastic mean", "Sigma mean", "All rules mean", "Raters mean"]:
        rho, p = spearmanr(st["Study severity"], st[col])
        tau, pt = kendalltau(st["Study severity"], st[col])
        corr.append({"Reference": col.replace(" mean", ""), "Spearman rho": round(rho, 3), "p": round(p, 3),
                     "Kendall tau": round(tau, 3), "Lowest stage": st.loc[st[col].idxmin(), "Stage"],
                     "Highest stage": st.loc[st[col].idxmax(), "Stage"]})
    corr = pd.DataFrame(corr)
    corr.to_csv(out / "table_stage_severity_rank_agreement.csv", index=False)

    # how much of practitioner rule severity is explained by the stage (eta squared, one-way)
    eta = []
    for src in ("Elastic", "Sigma"):
        x = r[r.source == src].drop_duplicates(["rule", "stage"])
        grand = x.score.mean()
        ss_b = sum(len(g) * (g.score.mean() - grand) ** 2 for _, g in x.groupby("stage"))
        ss_t = ((x.score - grand) ** 2).sum()
        spread = x.groupby("stage").score.agg(lambda v: f"{(v <= 2.2).mean():.0%} low / {(v >= 7.3).mean():.0%} high-or-critical")
        eta.append({"Source": src, "Rule-stage pairs": len(x), "Eta squared (stage)": round(ss_b / ss_t, 3),
                    "Within-stage spread (share low / high-or-critical)": "; ".join(f"{k}: {v}" for k, v in spread.items())})
    pd.DataFrame(eta).to_csv(out / "table_rule_severity_variance_by_stage.csv", index=False)

    # zone boundaries vs industry bands
    bands = []
    for name, scale in [("Study policy zones", STUDY_ZONES), ("CVSS v3.x qualitative rating", CVSS),
                        ("Elastic default risk score (/10)", ELASTIC)]:
        bands.append({"Scale": name, "Bands (lower bound to upper bound)":
                      "; ".join(f"{n} {lo:g}-{hi:g}" for n, lo, hi in scale),
                      "Inner boundaries": ", ".join(f"{hi:g}" for _, _, hi in scale[:-1])})
    pd.DataFrame(bands).to_csv(out / "table_threshold_bands.csv", index=False)

    # where each study stage at full confidence falls on each scale
    def band(v, scale):
        return next(n for n, lo, hi in scale if lo <= v < hi or (hi == 10.0 and v == 10.0))
    pos = pd.DataFrame([{"Stage": s, "Study severity (confidence 1.0)": STUDY[s],
                         "Study zone": band(STUDY[s], STUDY_ZONES), "CVSS band": band(STUDY[s], CVSS),
                         "Elastic band": band(STUDY[s], ELASTIC)} for s in STAGES])
    pos.to_csv(out / "table_stage_on_industry_bands.csv", index=False)

    meta = {"elastic_rules": int(r[r.source == "Elastic"].rule.nunique()),
            "sigma_rules": int(r[r.source == "Sigma"].rule.nunique()),
            "rule_tactic_pairs": int(len(r))}
    json.dump(meta, open(out / "external_benchmarks_meta.json", "w"), indent=1)
    pd.set_option("display.width", 250)
    print(meta)
    print(tac.to_string())
    print(st.drop(columns=[c for c in st.columns if c.endswith("CI]")]).to_string(index=False))
    print(corr.to_string(index=False))
    print(pd.DataFrame(eta)[["Source", "Rule-stage pairs", "Eta squared (stage)"]].to_string(index=False))
    print(pd.DataFrame(bands).to_string(index=False))
    print(pos.to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:5])
