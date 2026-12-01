"""Builds Phase4B_Qwen_Reports_CICIDS2017.ipynb with the prompt bank embedded."""
import base64
import gzip
import sys

import nbformat as nbf

bank_path, out_path = sys.argv[1], sys.argv[2]
blob = base64.b64encode(gzip.compress(open(bank_path, "rb").read(), mtime=0)).decode()

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Phase 4B: Qwen report generation for the CIC-IDS2017 reporting set

**Revision item:** Reviewer 1, point 3. The notebook generates incident reports for 300 CIC-IDS2017 events: 150 classified correctly and 150 misclassified. It uses exactly the UNSW-NB15 ablation design:

| Configuration | Prompt | Decoding |
|---|---|---|
| A1 Unconstrained | UNSW prompt bank v2, unchanged | Same as UNSW: greedy, max 420 new tokens, repetition penalty 1.0 |
| A2 Constrained, no SHAP | UNSW prompt bank v2, unchanged | Same as UNSW |
| A3 Constrained, full evidence | UNSW prompt bank v2, unchanged | Same as UNSW |
| C Submitted CIC prompt | The prompt of the submitted CIC-IDS2017 evaluation | Same as the submitted notebook: greedy, max 420, repetition penalty 1.05 |

A0 (template) and A4 (verifier) are not language-model runs. They are produced afterwards from the evidence bundles.

**Before running:** choose **Runtime → Change runtime type → T4 GPU**.

**Runtime:** about 2.5–3.5 hours in total, in the order A3 → A2 → A1 → C. Progress is saved to Drive every 5 reports. **If Colab disconnects, just choose Run all again.** Each configuration resumes where it stopped, and finished configurations are skipped.

**Send back:** `phase4B_reports_to_send.zip`, created at the end. If you run out of time, A3 is the most important configuration, then A2 and A1. C is optional.
""")

md("## 1. Install the same library versions as the UNSW-NB15 run")
code(r'''
import os, sys
MOCK = os.environ.get("PHASE4B_MOCK") == "1"     # used only for offline testing of this notebook
if not MOCK:
    !pip -q uninstall -y gradio gradio_client
    !pip -q install --upgrade "transformers==4.57.6" "accelerate==1.12.0" "huggingface_hub==0.36.2" "safetensors"
''')

md("## 2. Settings and prompt bank")
code(r'''
import json, time, gzip, base64, random, platform, shutil
from pathlib import Path
import numpy as np
import pandas as pd

if "google.colab" in sys.modules:
    from google.colab import drive
    drive.mount("/content/drive")

BASE = Path(os.environ.get("CIC_BASE_DIR", "/content/drive/MyDrive/Colab Notebooks/CIC-IDS-2017"))
OUT_DIR = Path(os.environ.get("PHASE4B_OUT_DIR", str(BASE / "results/phase4_cic_reports/4B_generation")))
OUT_DIR.mkdir(parents=True, exist_ok=True)

RUN_ORDER = ["A3_constrained_full", "A2_constrained_no_shap", "A1_unconstrained_full", "C_submitted_cic_prompt"]
DECODING = {
    "A1_unconstrained_full":  dict(max_new_tokens=420, repetition_penalty=1.0,  max_input_tokens=4096),
    "A2_constrained_no_shap": dict(max_new_tokens=420, repetition_penalty=1.0,  max_input_tokens=4096),
    "A3_constrained_full":    dict(max_new_tokens=420, repetition_penalty=1.0,  max_input_tokens=4096),
    "C_submitted_cic_prompt": dict(max_new_tokens=420, repetition_penalty=1.05, max_input_tokens=2048),
}
SAVE_EVERY = 5
SEED = 42
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"   # commit used for UNSW-NB15

PROMPT_BANK_GZ_B64 = "''' + blob + r'''"
bank = [json.loads(l) for l in gzip.decompress(base64.b64decode(PROMPT_BANK_GZ_B64)).decode("utf-8").splitlines() if l.strip()]
bank_df = pd.DataFrame(bank)
print(bank_df.groupby("configuration_id").event_id.count().to_string())
assert bank_df.groupby("configuration_id").event_id.nunique().eq(300).all() or MOCK
''')

md("## 3. Load Qwen (same method as the UNSW-NB15 run, pinned to the same model revision)")
code(r'''
if MOCK:
    class _Tok:
        pad_token_id = eos_token_id = 0
        def apply_chat_template(self, m, tokenize=False, add_generation_prompt=True):
            return m[0]["content"] + "\n" + m[1]["content"]
    tokenizer = _Tok()
    def generate_report(system_prompt, user_prompt, cfg):
        time.sleep(0.01)
        text = "Prediction Summary\nThe model predicted X.\n\nEvidence\n- a\n\nRisk and Policy\nr\n\nRecommended Action\na\n\nHuman Review\nh\n\nLimitations\nl"
        return dict(report_text=text, input_tokens=len(user_prompt) // 4, output_tokens=40,
                    generation_seconds=0.01, tokens_per_second=4000.0, reached_token_limit=False)
    environment = {"mock": True}
else:
    import torch, transformers, accelerate
    from transformers import AutoTokenizer, AutoModelForCausalLM
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU is unavailable. Select Runtime -> Change runtime type -> T4 GPU, then Run all.")
    torch.cuda.manual_seed_all(SEED)
    try:
        from google.colab import userdata
        HF_TOKEN = userdata.get("HF_TOKEN")
    except Exception:
        HF_TOKEN = None
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, trust_remote_code=True, token=HF_TOKEN)
    qwen_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION, torch_dtype=torch.float16,
                                                      device_map="auto", trust_remote_code=True, token=HF_TOKEN,
                                                      low_cpu_mem_usage=True)
    qwen_model.eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    qwen_model.generation_config.pad_token_id = tokenizer.pad_token_id
    environment = {"model_id": MODEL_ID, "model_revision": MODEL_REVISION,
                   "model_commit_hash": getattr(qwen_model.config, "_commit_hash", None),
                   "torch_version": torch.__version__, "transformers_version": transformers.__version__,
                   "accelerate_version": accelerate.__version__, "python_version": platform.python_version(),
                   "gpu": torch.cuda.get_device_name(0), "model_dtype": "float16", "random_seed": SEED,
                   "model_load_seconds": time.perf_counter() - t0, "decoding": DECODING}
    print(json.dumps(environment, indent=1))

    def generate_report(system_prompt, user_prompt, cfg):
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        chat_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(chat_text, return_tensors="pt", truncation=True, max_length=cfg["max_input_tokens"])
        device = next(qwen_model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        n_in = int(inputs["input_ids"].shape[1])
        torch.cuda.synchronize(); t = time.perf_counter()
        with torch.inference_mode():
            out = qwen_model.generate(**inputs, max_new_tokens=cfg["max_new_tokens"], do_sample=False, num_beams=1,
                                      repetition_penalty=cfg["repetition_penalty"], use_cache=True,
                                      pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        torch.cuda.synchronize(); secs = time.perf_counter() - t
        gen = out[0, n_in:]
        n_out = int(gen.shape[0])
        return dict(report_text=tokenizer.decode(gen, skip_special_tokens=True).strip(), input_tokens=n_in,
                    output_tokens=n_out, generation_seconds=secs, tokens_per_second=n_out / max(secs, 1e-9),
                    reached_token_limit=bool(n_out >= cfg["max_new_tokens"]))

with open(OUT_DIR / "qwen_environment.json", "w") as fh:
    json.dump(environment, fh, indent=2)
''')

md("## 4. Generate reports (checkpointed; safe to re-run after a disconnection)")
code(r'''
def run_configuration(cid):
    cdir = OUT_DIR / cid
    cdir.mkdir(exist_ok=True)
    ckpt = cdir / "raw_generation_checkpoint.jsonl"
    final_csv = cdir / f"{cid}_raw_reports.csv"
    prompts = bank_df[bank_df.configuration_id == cid].reset_index(drop=True)
    done = {}
    if ckpt.exists():
        for line in open(ckpt, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r["generation_status"] == "success":
                    done[r["event_id"]] = r
    todo = prompts[~prompts.event_id.isin(done)]
    print(f"\n=== {cid}: {len(done)} already done, {len(todo)} to generate")
    buffer, t_run = [], time.perf_counter()
    for i, p in enumerate(todo.itertuples(), start=1):
        try:
            g = generate_report(p.system_prompt, p.user_prompt, DECODING[cid])
            rec = {"event_id": p.event_id, "configuration_id": cid, "prompt_version": p.prompt_version,
                   "generation_status": "success", "generation_error": None, **g,
                   "report_words": len(g["report_text"].split())}
        except Exception as e:  # keep going; failed events are retried on the next run
            rec = {"event_id": p.event_id, "configuration_id": cid, "prompt_version": p.prompt_version,
                   "generation_status": "failed", "generation_error": repr(e)[:500], "report_text": None,
                   "input_tokens": None, "output_tokens": None, "generation_seconds": None,
                   "tokens_per_second": None, "reached_token_limit": None, "report_words": None}
        buffer.append(rec)
        if rec["generation_status"] == "success":
            done[p.event_id] = rec
        if len(buffer) >= SAVE_EVERY or i == len(todo):
            with open(ckpt, "a", encoding="utf-8") as fh:
                for r in buffer:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            buffer = []
            el = time.perf_counter() - t_run
            print(f"  {cid}: {len(done)}/300  |  last: {rec['generation_status']}, "
                  f"{rec['output_tokens']} tokens  |  {el / 60:.1f} min this run, "
                  f"~{el / i * (len(todo) - i) / 60:.0f} min left")
    table = pd.DataFrame([done[e] for e in prompts.event_id if e in done])
    table.to_csv(final_csv, index=False)
    summary = {"configuration_id": cid, "expected_reports": len(prompts), "successful_reports": len(table),
               "reports_reaching_token_limit": int(table.reached_token_limit.sum()) if len(table) else 0,
               "mean_input_tokens": float(table.input_tokens.mean()) if len(table) else None,
               "mean_output_tokens": float(table.output_tokens.mean()) if len(table) else None,
               "mean_generation_seconds": float(table.generation_seconds.mean()) if len(table) else None,
               "decoding": DECODING[cid]}
    with open(cdir / f"{cid}_generation_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary))
    return summary

summaries = [run_configuration(cid) for cid in RUN_ORDER]
''')

md("## 5. Package the reports to send back")
code(r'''
pd.DataFrame(summaries).to_csv(OUT_DIR / "generation_summary_all.csv", index=False)
tmp = OUT_DIR.parent / "_phase4B_send"
if tmp.exists():
    shutil.rmtree(tmp)
tmp.mkdir()
shutil.copy(OUT_DIR / "qwen_environment.json", tmp)
shutil.copy(OUT_DIR / "generation_summary_all.csv", tmp)
for cid in RUN_ORDER:
    for f in (OUT_DIR / cid).glob("*"):
        if f.suffix in (".csv", ".json"):
            shutil.copy(f, tmp / f.name)
zip_base = OUT_DIR.parent / "phase4B_reports_to_send"
shutil.make_archive(str(zip_base), "zip", tmp)
shutil.rmtree(tmp)
print(pd.DataFrame(summaries)[["configuration_id", "successful_reports", "reports_reaching_token_limit",
                               "mean_output_tokens", "mean_generation_seconds"]].to_string(index=False))
print(f"\nDone. Send this file: {zip_base}.zip")
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"},
                  "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}}
nbf.write(nb, out_path)
print("written", len(cells), "cells;", round(len(blob) / 1e6, 2), "MB prompt bank")
