"""
Phase 6 (Reviewer 1, points 6 and 9): sensitivity of the policy zones to the
stage severities, the stage mapping, the zone thresholds and asset criticality.

The study's policy is the baseline and is not changed. Each scenario recomputes
risk = clip(stage severity x confidence x asset criticality, 0, 10), rounded to
4 decimals as in the evidence bundles, and the policy zone (lower bound
inclusive), for every test event of:
  UNSW-NB15 official split, UNSW-NB15 conservative split, CIC-IDS2017 Protocol B.
Confidence is the out-of-fold calibrated confidence of Phase 3 (per-predicted-class
top-label isotonic, cross-fitting repeat 0, as used for the Phase 4 bundles); raw
confidence is reported as a second variant.
Human-review routing depends only on confidence, and report grounding (Phases 1,
4 and 5) is judged against each event's own evidence bundle, so neither depends
on these scenarios.

Usage: python sensitivity.py <repo_root> <benchmarks_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedKFold

REPO = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(REPO / "datasets" / "cicids2017" / "phase3_calibration"))
from calibration_analysis import TopLabelIsoPerClass, load_cic, load_unsw  # noqa: E402

BENCH, OUT = Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
SEED, DRAWS = 42, 1000
ZONES = ["Monitor", "Alert", "Block", "Isolation", "Critical Escalation"]
STAGES = ["Normal", "Reconnaissance", "Credential Access", "Exploitation", "Impact / Availability",
          "Command and Control", "Advanced Intrusion"]
SEV = {"Normal": 0.0, "Reconnaissance": 3.0, "Credential Access": 6.0, "Exploitation": 6.5,
       "Impact / Availability": 7.0, "Command and Control": 8.0, "Advanced Intrusion": 8.5}
THR = (2.0, 5.0, 7.0, 8.5)
MAP = {  # study mapping: CIC from configs/risk_policy.yaml, UNSW from the evidence bundles
    "BENIGN": "Normal", "PortScan": "Reconnaissance", "FTP-Patator": "Credential Access",
    "SSH-Patator": "Credential Access", "Web Attack - Brute Force": "Exploitation",
    "Web Attack - XSS": "Exploitation", "Web Attack - Sql Injection": "Exploitation",
    "Web Attack - SQL Injection": "Exploitation", "DDoS": "Impact / Availability",
    "DoS Hulk": "Impact / Availability", "DoS GoldenEye": "Impact / Availability",
    "DoS slowloris": "Impact / Availability", "DoS Slowhttptest": "Impact / Availability",
    "Heartbleed": "Impact / Availability", "Bot": "Command and Control", "Infiltration": "Advanced Intrusion",
    "Normal": "Normal", "Analysis": "Reconnaissance", "Backdoor": "Command and Control",
    "DoS": "Impact / Availability", "Exploits": "Exploitation", "Fuzzers": "Exploitation",
    "Generic": "Exploitation", "Reconnaissance": "Reconnaissance", "Shellcode": "Advanced Intrusion",
    "Worms": "Advanced Intrusion"}
# alternative mapping: where ATT&CK (v20.1) or both raters point to a different stage
ALT_MAP = {"Shellcode": "Exploitation", "Fuzzers": "Impact / Availability", "Heartbleed": "Exploitation",
           "Web Attack - Brute Force": "Credential Access"}


def zones(sev_of_event, conf, thr=THR, crit=1.0):
    risk = np.round(np.minimum(10.0, np.maximum(0.0, sev_of_event * conf * crit)), 4)
    return np.searchsorted(np.asarray(thr), risk, side="right")


def oof_conf(y, P):
    strat = y.copy()
    counts = np.bincount(y, minlength=P.shape[1])
    strat[counts[y] < 2] = -1
    cal = np.zeros(len(y))
    for a, b in StratifiedKFold(n_splits=2, shuffle=True, random_state=0).split(P, strat):
        Q = TopLabelIsoPerClass().fit(P[a], y[a]).transform(P[b])
        cal[b] = Q[np.arange(len(b)), P[b].argmax(1)]
    return cal


def load_sets():
    sets = {}
    unsw = REPO / "datasets" / "unsw_nb15" / "phase3_calibration" / "inputs"
    for proto, name in [("official", "UNSW-NB15 official"), ("conservative", "UNSW-NB15 conservative")]:
        y, P, classes, _ = load_unsw(unsw, proto)
        sets[name] = (y, P, classes)
    y, P, classes, _ = load_cic(REPO / "datasets" / "cicids2017" / "phase2_leakage" / "results" / "predictions"
                                / "test_predictions_B.csv.gz")
    sets["CIC-IDS2017 Protocol B"] = (y, P, classes)
    return sets


def compare(base, new):
    ch = base != new
    return {"zone changed": ch.mean(), "moved up": (new > base).mean(), "moved down": (new < base).mean(),
            "moved 2+ zones": (np.abs(new - base) >= 2).mean(),
            "weighted kappa vs baseline": cohen_kappa_score(base, new, weights="linear", labels=list(range(5)))}


def main():
    bench = pd.read_csv(BENCH / "table_stage_severity_benchmarks.csv").set_index("Stage")
    sev_raters = dict(SEV, **bench["Raters mean"].to_dict())
    sev_rules = dict(SEV, **bench["All rules mean"].to_dict())
    rng = np.random.default_rng(SEED)
    sev_draws = [dict(SEV, **{s: float(np.clip(SEV[s] + rng.uniform(-1, 1), 0, 10)) for s in STAGES[1:]})
                 for _ in range(DRAWS)]
    thr_draws = [tuple(np.sort(np.asarray(THR) + rng.uniform(-0.5, 0.5, 4))) for _ in range(DRAWS)]

    scen = {
        "Severities: raters' mean": dict(sev=sev_raters),
        "Severities: practitioner rules (Elastic + Sigma mean)": dict(sev=sev_rules),
        "Mapping: ATT&CK / rater alternative (4 classes)": dict(mapping=ALT_MAP),
        "Thresholds: Elastic bands (2.2, 4.8, 7.4) + 8.5": dict(thr=(2.2, 4.8, 7.4, 8.5)),
        "Thresholds: CVSS bands (0.1, 4, 7, 9)": dict(thr=(0.1, 4.0, 7.0, 9.0)),
        "Thresholds: all -0.5": dict(thr=tuple(t - 0.5 for t in THR)),
        "Thresholds: all +0.5": dict(thr=tuple(t + 0.5 for t in THR)),
        "Thresholds: all -1.0": dict(thr=tuple(t - 1.0 for t in THR)),
        "Thresholds: all +1.0": dict(thr=tuple(t + 1.0 for t in THR)),
        "Asset criticality 0.8 (low tier)": dict(crit=0.8),
        "Asset criticality 1.2 (high tier)": dict(crit=1.2),
    }
    rows, dist_rows, mc_rows, class_rows = [], [], [], []
    for name, (y, P, classes) in load_sets().items():
        pred = np.asarray(classes)[P.argmax(1)]
        attack = np.array([MAP[c] != "Normal" for c in pred])
        for conf_name, conf in [("calibrated", oof_conf(y, P)), ("raw", P.max(1))]:
            def run(sev=SEV, mapping=None, thr=THR, crit=1.0):
                m = dict(MAP, **(mapping or {}))
                s = np.array([sev[m[c]] for c in pred])
                return zones(s, conf, thr, crit)
            base = run()
            for z in range(5):
                dist_rows.append({"Dataset": name, "Confidence": conf_name, "Scenario": "Baseline (study policy)",
                                  "Zone": ZONES[z], "Share of events": (base == z).mean(),
                                  "Share of attack predictions": (base[attack] == z).mean()})
            for sname, kw in scen.items():
                new = run(**kw)
                r = compare(base, new)
                ra = compare(base[attack], new[attack])
                rows.append({"Dataset": name, "Confidence": conf_name, "Scenario": sname, "Events": len(base),
                             **r, "zone changed (attack predictions)": ra["zone changed"]})
                for z in range(5):
                    dist_rows.append({"Dataset": name, "Confidence": conf_name, "Scenario": sname, "Zone": ZONES[z],
                                      "Share of events": (new == z).mean(),
                                      "Share of attack predictions": (new[attack] == z).mean()})
                if sname.startswith("Mapping"):
                    for c in sorted(set(pred) & set(ALT_MAP)):
                        m = pred == c
                        class_rows.append({"Dataset": name, "Confidence": conf_name, "Predicted class": c,
                                           "Study stage": MAP[c], "Alternative stage": ALT_MAP[c],
                                           "Events": int(m.sum()), "Zone changed": (base[m] != new[m]).mean(),
                                           "Baseline zones": pd.Series(np.asarray(ZONES)[base[m]]).value_counts().to_dict(),
                                           "Alternative zones": pd.Series(np.asarray(ZONES)[new[m]]).value_counts().to_dict()})
            for mc_name, draws in [("Severities each +/-1 (uniform)", [dict(sev=s) for s in sev_draws]),
                                   ("Thresholds each +/-0.5 (uniform)", [dict(thr=t) for t in thr_draws]),
                                   ("Both together", [dict(sev=s, thr=t) for s, t in zip(sev_draws, thr_draws)])]:
                ch = np.array([(run(**kw) != base)[attack].mean() for kw in draws])
                mc_rows.append({"Dataset": name, "Confidence": conf_name, "Perturbation": mc_name, "Draws": len(ch),
                                "Median share of attack predictions changing zone": np.median(ch),
                                "95% range": f"{np.percentile(ch, 2.5):.3f}-{np.percentile(ch, 97.5):.3f}",
                                "Max": ch.max()})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "table_sensitivity_scenarios.csv", index=False)
    pd.DataFrame(dist_rows).to_csv(OUT / "table_sensitivity_zone_distribution.csv", index=False)
    pd.DataFrame(mc_rows).to_csv(OUT / "table_sensitivity_monte_carlo.csv", index=False)
    pd.DataFrame(class_rows).to_csv(OUT / "table_sensitivity_alternative_mapping_by_class.csv", index=False)
    json.dump({"baseline_severity": SEV, "baseline_thresholds": THR, "alternative_mapping": ALT_MAP,
               "raters_mean_severity": sev_raters, "rules_mean_severity": sev_rules, "monte_carlo_draws": DRAWS,
               "seed": SEED}, open(OUT / "sensitivity_meta.json", "w"), indent=1)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    show = t[t.Confidence == "calibrated"].copy()
    for c in ["zone changed", "moved up", "moved down", "moved 2+ zones", "zone changed (attack predictions)"]:
        show[c] = (100 * show[c]).round(1)
    print(show.drop(columns=["Confidence"]).round(3).to_string(index=False))
    print(pd.DataFrame(mc_rows).round(3).to_string(index=False))
    print(pd.DataFrame(class_rows)[["Dataset", "Confidence", "Predicted class", "Events", "Zone changed"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
