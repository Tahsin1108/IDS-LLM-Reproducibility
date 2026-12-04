"""
Phase 5: check that each Colab notebook scored exactly the committed inputs.

For each run, the claims and premises embedded in the notebook (gzip + base64) are
decoded, their SHA-256 is compared with the one the run recorded in
nli_environment.json, and their content is compared with inputs/<version>.

Usage (from this folder): python scripts/verify_payloads.py
"""
import base64
import gzip
import hashlib
import json

import nbformat
import pandas as pd

RUNS = [("notebooks/Phase5_NLI_Faithfulness_v1.ipynb", "nli_outputs/v1", "inputs/v1/claims.csv.gz",
         "inputs/v1/premises.jsonl.gz", "claim_text"),
        ("notebooks/Phase5_NLI_Faithfulness_v2.ipynb", "nli_outputs/v2", "inputs/v2/claims.csv.gz",
         "inputs/v2/premises.jsonl.gz", "claim_text_nli"),
        ("notebooks/Phase5_NLI_Faithfulness_v21_update.ipynb", "nli_outputs/v2.1_delta", "inputs/v2.1/delta_claims.csv.gz",
         "inputs/v2.1/premises.jsonl.gz", "claim_text_nli")]

ok_all = True
for nb_path, out_dir, claims_path, prem_path, col in RUNS:
    nb = nbformat.read(nb_path, as_version=4)
    src = next(c.source for c in nb.cells if c.cell_type == "code" and "BLOB = (" in c.source)
    blob = "".join(l.strip().strip('"') for l in src.split("BLOB = (")[1].split(")")[0].splitlines() if l.strip())
    raw = gzip.decompress(base64.b64decode(blob))
    sha = hashlib.sha256(raw).hexdigest()
    recorded = json.load(open(f"{out_dir}/nli_environment.json"))["payload_sha256"]
    data = json.loads(raw)
    emb = pd.DataFrame(data["claims"])
    ref = pd.read_csv(claims_path, low_memory=False)
    same_claims = (emb.claim_id.tolist() == ref.claim_id.tolist() and emb.premise_id.tolist() == ref.premise_id.tolist()
                   and emb.claim_text.tolist() == ref[col].tolist())
    prem = {json.loads(l)["premise_id"]: json.loads(l)["text"] for l in gzip.open(prem_path, "rt", encoding="utf-8")}
    same_prem = all(prem.get(k) == v for k, v in data["premises"].items())
    ok = sha == recorded and same_claims and same_prem
    ok_all &= ok
    print(f"{nb_path}: sha {sha[:12]} (run recorded {recorded[:12]}), claims match {same_claims}, "
          f"premises match {same_prem} -> {'OK' if ok else 'MISMATCH'}")
print("all runs verified" if ok_all else "VERIFICATION FAILED")
