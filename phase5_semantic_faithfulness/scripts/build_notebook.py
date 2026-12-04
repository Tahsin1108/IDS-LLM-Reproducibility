"""
Builds Phase5_NLI_Faithfulness.ipynb: scores every (premise, claim) pair with two
NLI models on a Colab T4 GPU. The claims and premises from build_claims.py are
embedded (gzip + base64), so the notebook needs no uploads.

Usage: python build_notebook.py <claims.csv> <premises.jsonl> <out.ipynb>
"""
import base64
import gzip
import hashlib
import json
import sys

import nbformat as nbf
import pandas as pd

claims_path, premises_path, out_path = sys.argv[1:4]
TAG = sys.argv[4] if len(sys.argv) > 4 else "v2"
NOTES = {
    "v2": ("**Version 2** of the inputs: every number in the evidence is shown exactly as the prompt supplied it, "
           "and numbers in the reports that are correct within rounding are written in that exact form before scoring."),
    "v2.1-delta": ("**Version 2.1 update (154 claims only).** Version 2 sometimes matched a rounded number to the "
                   "wrong field (for example \"confidence 1.0000\" to an asset criticality of 1). Version 2.1 matches each "
                   "number to the field named next to it. Only the 154 claims whose model input changed are scored "
                   "here; all other version 2 scores are unchanged. Takes about 5 minutes."),
}
FOLDER = "phase5_nli_" + TAG.replace(".", "")
claims = (pd.read_csv(claims_path, low_memory=False)[["claim_id", "premise_id", "claim_text_nli"]]
          .rename(columns={"claim_text_nli": "claim_text"}))   # v2: numbers canonicalised
opener = gzip.open if premises_path.endswith(".gz") else open
premises = [json.loads(l) for l in opener(premises_path, "rt", encoding="utf-8") if l.strip()]
premises = [p for p in premises if p["premise_id"] in set(claims.premise_id)]
payload = json.dumps({"claims": claims.to_dict(orient="list"),
                      "premises": {p["premise_id"]: p["text"] for p in premises}},
                     ensure_ascii=False, separators=(",", ":")).encode("utf-8")
sha = hashlib.sha256(payload).hexdigest()
blob = base64.b64encode(gzip.compress(payload, compresslevel=9, mtime=0)).decode("ascii")
lines = [blob[i:i + 4000] for i in range(0, len(blob), 4000)]

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md("""# Phase 5: entailment-based semantic faithfulness (Reviewer 1, point 5)

Every generated report was split into claims (sentences or bullets). Each claim is paired with a
**premise**: a plain-English rendering of exactly the evidence that the configuration's prompt gave the
language model. Two independent NLI models judge whether the premise **entails**, **contradicts** or is
**neutral** to (does not support) each claim.

| Model | Why |
|---|---|
| `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | strong NLI model trained on 5 NLI datasets |
| `roberta-large-mnli` | the classic MNLI baseline, different architecture and training data |

**Runtime:** Runtime → Change runtime type → **T4 GPU**. Results are kept in the Colab session; set
`USE_DRIVE = True` in the settings cell to save them to Google Drive instead (then a disconnected run resumes).

No Hugging Face token is needed (both models are public).

**Output:** `""" + FOLDER + "_results.zip" + """`, downloaded at the end. Send it back.\n\n""" + NOTES[TAG])

code(f"""# ---- settings ----
import os
MOCK = os.environ.get("PHASE5_MOCK") == "1"   # local pipeline test only; leave False on Colab
INPUT_VERSION = "{TAG}"
USE_DRIVE = False     # True: save to Google Drive (results/{FOLDER}) so an interrupted run can resume
MODELS = {{
    "deberta": "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
    "roberta": "roberta-large-mnli",
}}
BATCH_SIZE = 32
MAX_LENGTH = 512
CHUNK = 2048            # pairs per checkpoint
PAYLOAD_SHA256 = "{sha}"
""")

code("""# ---- install (Colab already has torch and transformers) ----
if not MOCK:
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "sentencepiece", "protobuf"], check=True)
""")

code(f"""# ---- output folder ----
from pathlib import Path
OUT = Path(os.environ.get("PHASE5_OUT", "/content/results/{FOLDER}"))
if USE_DRIVE and not MOCK:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = Path("/content/drive/MyDrive/results/{FOLDER}")
OUT.mkdir(parents=True, exist_ok=True)
print("Saving to", OUT)
""")

code("# ---- embedded claims and premises ----\nBLOB = (\n" +
     "\n".join(f'    "{l}"' for l in lines) + "\n)\n" +
     """import base64, gzip, hashlib, json
raw = gzip.decompress(base64.b64decode(BLOB))
assert hashlib.sha256(raw).hexdigest() == PAYLOAD_SHA256, "embedded data corrupted"
DATA = json.loads(raw)
import pandas as pd
claims = pd.DataFrame(DATA["claims"])
PREMISES = DATA["premises"]
claims["premise_text"] = claims.premise_id.map(PREMISES)
assert claims.premise_text.notna().all()
claims["_len"] = claims.premise_text.str.len() + claims.claim_text.str.len()
claims = claims.sort_values(["_len", "claim_id"]).reset_index(drop=True)   # similar lengths batch faster
print(f"{len(claims):,} claims, {len(PREMISES):,} premises")
""")

code("""# ---- model loading and scoring ----
import time
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if not MOCK:
    assert DEVICE == "cuda", "Switch the runtime to a T4 GPU (Runtime > Change runtime type)."
print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")


def load(name):
    if MOCK:
        from mock_nli import mock_model
        return mock_model(claims)
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).to(DEVICE).eval()
    return tok, model


def label_index(model):
    m = {v.lower(): int(k) for k, v in model.config.id2label.items()}
    idx = {lab: m[lab] for lab in ("entailment", "neutral", "contradiction")}
    assert len(set(idx.values())) == 3, model.config.id2label
    return idx


@torch.inference_mode()
def score(tok, model, prem, hyp):
    enc = tok(prem, hyp, truncation="only_first", max_length=MAX_LENGTH, padding=True, return_tensors="pt")
    enc = {k: v.to(DEVICE) for k, v in enc.items()}
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
        logits = model(**enc).logits
    return torch.softmax(logits.float(), dim=-1).cpu().numpy()
""")

code("""# ---- run both models, checkpointed ----
env = {"input_version": INPUT_VERSION, "payload_sha256": PAYLOAD_SHA256, "n_pairs": int(len(claims)), "batch_size": BATCH_SIZE,
       "max_length": MAX_LENGTH, "torch": torch.__version__, "mock": MOCK,
       "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu", "models": {}}
import transformers
env["transformers"] = transformers.__version__

for tag, name in MODELS.items():
    final = OUT / f"nli_{tag}.csv.gz"
    if final.exists():
        print(tag, "already done:", final); continue
    tok, model = load(name)
    idx = label_index(model)
    env["models"][tag] = {"name": name, "commit": getattr(model.config, "_commit_hash", None),
                          "id2label": model.config.id2label}
    # how many pairs exceed the length limit (premise is truncated, never the claim)
    n_tok = [len(x) for x in tok(claims.premise_text.tolist(), claims.claim_text.tolist(), truncation=False)["input_ids"]]
    claims[f"{tag}_tokens"] = n_tok
    t0 = time.time()
    for start in range(0, len(claims), CHUNK):
        part = OUT / f"_part_{tag}_{start:06d}.csv"
        if part.exists():
            continue
        block = claims.iloc[start:start + CHUNK]
        probs = np.vstack([score(tok, model, block.premise_text.iloc[i:i + BATCH_SIZE].tolist(),
                                 block.claim_text.iloc[i:i + BATCH_SIZE].tolist())
                           for i in range(0, len(block), BATCH_SIZE)])
        out = pd.DataFrame({"claim_id": block.claim_id.values,
                            "p_entailment": probs[:, idx["entailment"]],
                            "p_neutral": probs[:, idx["neutral"]],
                            "p_contradiction": probs[:, idx["contradiction"]],
                            "n_tokens": block[f"{tag}_tokens"].values})
        out.to_csv(part, index=False)
        done = min(start + CHUNK, len(claims))
        print(f"{tag}: {done:,}/{len(claims):,} pairs, {time.time() - t0:.0f}s", flush=True)
    parts = sorted(OUT.glob(f"_part_{tag}_*.csv"))
    res = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    assert len(res) == len(claims) and res.claim_id.is_unique
    res["label"] = res[["p_entailment", "p_neutral", "p_contradiction"]].values.argmax(1)
    res["label"] = res.label.map({0: "entailment", 1: "neutral", 2: "contradiction"})
    res["truncated"] = res.n_tokens > MAX_LENGTH
    res.to_csv(final, index=False, compression="gzip")
    for p in parts:
        p.unlink()
    env["models"][tag]["seconds"] = round(time.time() - t0, 1)
    print(tag, "finished:", res.label.value_counts().to_dict(), "| truncated pairs:", int(res.truncated.sum()))
    del model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

env_path = OUT / "nli_environment.json"
old = json.loads(env_path.read_text()) if env_path.exists() else {"models": {}}
old_models = old.get("models", {}); old_models.update(env["models"]); env["models"] = old_models
env_path.write_text(json.dumps(env, indent=1, default=str))
""")

code("""# ---- quick look (full analysis is done offline) ----
ids = claims.claim_id.str.split("|", expand=True)
look = pd.DataFrame({"claim_id": claims.claim_id, "dataset": ids[0].map({"UNSW": "UNSW-NB15", "CIC-": "CIC-IDS2017"}),
                     "configuration": ids[1].replace({"NEG": "A0 with planted error"})})
for tag in MODELS:
    r = pd.read_csv(OUT / f"nli_{tag}.csv.gz")[["claim_id", "label"]].rename(columns={"label": tag})
    look = look.merge(r, on="claim_id")
for tag in MODELS:
    print(f"\\n{tag}: share of claims per label")
    print((pd.crosstab([look.dataset, look.configuration], look[tag], normalize="index") * 100).round(1).to_string())
""")

code(f"""# ---- package for download ----
import shutil
FOLDER = "{FOLDER}"
zip_path = shutil.make_archive("/content/" + FOLDER + "_results" if not MOCK else str(OUT.parent / (FOLDER + "_results")),
                               "zip", OUT)
print("Download this file and send it back:", zip_path)
if not MOCK:
    try:
        from google.colab import files
        files.download(zip_path)
    except Exception:
        pass
""")

nb["cells"] = cells
nb["metadata"] = {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                  "kernelspec": {"name": "python3", "display_name": "Python 3"},
                  "language_info": {"name": "python"}}
nbf.write(nb, out_path)
print("wrote", out_path, f"({len(blob) / 1e6:.2f} MB embedded, sha256 {sha[:12]})")
