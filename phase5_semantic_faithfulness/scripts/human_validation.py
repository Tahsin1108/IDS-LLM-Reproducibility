"""
Phase 5 human validation of the NLI judgements.

  sample  draws 100 claims from the language-model runs (A1, A2, A3, C), stratified
          by the ensemble NLI label (34 entailment, 33 neutral, 33 contradiction),
          spread over datasets and configurations. Writes the blind sheet
          (premise + claim, no model output) and a separate key.
  score   compares the human labels with the NLI labels (ensemble and each model).

Usage:
  python human_validation.py sample <nli_claim_level.csv.gz> <premises.jsonl> <out_dir>
  python human_validation.py score  <labelled.csv|xlsx> <key.csv> <out_dir>
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

SEED = 42
QUOTA = {"entailment": 34, "neutral": 33, "contradiction": 33}
HUMAN_MAP = {"supported": "entailment", "not supported": "neutral", "contradicted": "contradiction"}
LABELS = ["entailment", "neutral", "contradiction"]


def sample(claim_level, premises_path, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(claim_level, low_memory=False)
    pool = c[c.primary & c.configuration.isin(["A1", "A2", "A3", "C"])].copy()
    rng = np.random.default_rng(SEED)
    picks = []
    for lab, k in QUOTA.items():
        p = pool[pool.ens_label == lab]
        cells = sorted(p.groupby(["dataset", "configuration"]).groups)
        # round-robin over dataset x configuration cells so each is represented
        order = {cell: list(rng.permutation(p[(p.dataset == cell[0]) & (p.configuration == cell[1])].index))
                 for cell in cells}
        chosen = []
        while len(chosen) < k and any(order.values()):
            for cell in cells:
                if order[cell] and len(chosen) < k:
                    idx = order[cell].pop()
                    # at most one claim per report, so the sample covers many reports
                    rep = (p.at[idx, "dataset"], p.at[idx, "configuration"], p.at[idx, "event_id"])
                    if rep not in {(pool.at[j, "dataset"], pool.at[j, "configuration"], pool.at[j, "event_id"])
                                   for j in chosen + picks}:
                        chosen.append(idx)
        picks += chosen
    s = pool.loc[picks].sample(frac=1, random_state=SEED).reset_index(drop=True)   # shuffle: no label order
    s.insert(0, "item", np.arange(1, len(s) + 1))
    opener = gzip.open if str(premises_path).endswith(".gz") else open
    prem = {json.loads(l)["premise_id"]: json.loads(l)["text"] for l in opener(premises_path, "rt", encoding="utf-8")}
    s["premise_text"] = s.premise_id.map(prem)
    s[["item", "premise_text", "claim_text"]].assign(human_label="", note="").to_csv(
        out / "human_validation_blind.csv", index=False)
    key = s[["item", "claim_id", "dataset", "configuration", "event_id", "claim_type", "ens_label",
             "deberta_label", "roberta_label", "ens_p_entailment", "ens_p_neutral", "ens_p_contradiction"]]
    key.to_csv(out / "human_validation_key.csv", index=False)
    return s


def score(labelled, key_path, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lab = pd.read_excel(labelled) if str(labelled).endswith("xlsx") else pd.read_csv(labelled)
    lab = lab[["item", "human_label"]].dropna()
    lab["human"] = lab.human_label.str.strip().str.lower().map(HUMAN_MAP)
    assert lab.human.notna().all(), lab[lab.human.isna()]
    m = lab.merge(pd.read_csv(key_path), on="item", validate="one_to_one")
    rows = []
    for judge in ("ens", "deberta", "roberta"):
        y, h = m[f"{judge}_label"], m.human
        row = {"Judge": judge, "Items": len(m), "Exact agreement": f"{100 * (y == h).mean():.1f}%",
               "Cohen's kappa (3 classes)": round(cohen_kappa_score(h, y), 3),
               "Kappa, supported vs not": round(cohen_kappa_score(h == "entailment", y == "entailment"), 3)}
        for l in ("entailment", "contradiction"):
            tp = int(((y == l) & (h == l)).sum())
            row[f"Precision {l}"] = f"{100 * tp / max(int((y == l).sum()), 1):.1f}%"
            row[f"Recall {l}"] = f"{100 * tp / max(int((h == l).sum()), 1):.1f}%"
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(out / "table_human_validation_agreement.csv", index=False)
    cm = pd.DataFrame(confusion_matrix(m.human, m.ens_label, labels=LABELS),
                      index=[f"human: {l}" for l in LABELS], columns=[f"ensemble: {l}" for l in LABELS])
    cm.to_csv(out / "table_human_validation_confusion.csv")
    m.to_csv(out / "human_validation_merged.csv", index=False)
    print(res.to_string(index=False))
    print(cm.to_string())
    return res


if __name__ == "__main__":
    if sys.argv[1] == "sample":
        sample(*sys.argv[2:5])
    else:
        score(*sys.argv[2:5])
