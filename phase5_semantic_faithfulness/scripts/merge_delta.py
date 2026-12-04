"""
Phase 5: combine the version 2 NLI scores with the version 2.1 update run.

Version 2.1 changed the model input of 154 claims only (field-aware number matching).
Their scores come from the update run; all other claims keep their version 2 scores.

Usage: python merge_delta.py <nli_outputs/v2> <nli_outputs/v2.1_delta> <nli_outputs/v2.1>
"""
import sys
from pathlib import Path

import pandas as pd

v2, delta, out = map(Path, sys.argv[1:4])
out.mkdir(parents=True, exist_ok=True)
for tag in ("deberta", "roberta"):
    base = pd.read_csv(v2 / f"nli_{tag}.csv.gz")
    d = pd.read_csv(delta / f"nli_{tag}.csv.gz")
    assert set(d.claim_id) <= set(base.claim_id)
    m = pd.concat([base[~base.claim_id.isin(d.claim_id)], d]).set_index("claim_id").loc[base.claim_id].reset_index()
    m["scored_in"] = m.claim_id.isin(d.claim_id).map({True: "v2.1-delta", False: "v2"})
    m.to_csv(out / f"nli_{tag}.csv.gz", index=False)
    print(tag, len(m), m.scored_in.value_counts().to_dict())
