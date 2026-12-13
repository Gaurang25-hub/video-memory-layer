"""Arm 4, the held-out test: Qwen answers the 274 test questions with the learned dense notes (Colab, one L4 GPU).

Run split.py, development.py and ablation.py first; they save split.json and arm4_fitted_test_notes.json.
Cells are marked with "# %%"; run them top to bottom. The Qwen part of the ablation runs at the end of this
session with:  %run -i src/video_memory/ablation.py
"""

import subprocess


def run(cmd: str) -> None:
    subprocess.run(cmd, shell=True, check=False)


# %% 1. GPU and folders
import os

from google.colab import drive

run("nvidia-smi --query-gpu=name,memory.total --format=csv")
drive.mount("/content/drive")
BASE, ROOT = "/content", "/content/drive/MyDrive/toc_project"
DATA, RES, VIDS = f"{ROOT}/data", f"{ROOT}/results", f"{BASE}/videos"
for d in (DATA, RES, VIDS):
    os.makedirs(d, exist_ok=True)
os.environ["HF_HOME"] = f"{BASE}/hf_cache"
SPLIT, FITTED, OUT4 = f"{RES}/split.json", f"{RES}/arm4_fitted_test_notes.json", f"{RES}/arm4.jsonl"
assert os.path.exists(SPLIT) and os.path.exists(FITTED), "put split.json and arm4_fitted_test_notes.json in results/"

# %% 2. Tools and TOC-Bench's own code (same transformers as Arms 1-3)
run("pip -q install transformers==5.25.1 accelerate huggingface_hub pandas scipy")
run(f"git clone -q --depth 1 https://github.com/cjzcjz666/toc_bench.git {BASE}/toc_bench_code 2>/dev/null || true")
import sys

sys.path.insert(0, f"{BASE}/toc_bench_code")
from answer_extractor import extract
from eval_runner import build_prompt, get_max_tokens, sample_frames_uniform

# %% 3. The 274 test questions and the learned notes
import json

from huggingface_hub import hf_hub_download, login, snapshot_download

REPO = "anonymous-video-benchmark/toc_bench"
qpath = f"{DATA}/data/test.jsonl"
if not os.path.exists(qpath):
    qpath = hf_hub_download(REPO, "data/test.jsonl", repo_type="dataset", local_dir=DATA)
rows = {q["qa_id"]: q for q in map(json.loads, open(qpath))}
split, fitted = json.load(open(SPLIT)), json.load(open(FITTED))
notes4 = fitted["fitted_notes"]
sub = [rows[q] for q in split["test"]]
print(len(sub), "test questions |", sum(v is not None for v in notes4.values()), "with a note |", fitted["setting"])

# %% 4. Hugging Face login, then the test videos
login()  # paste the token in the box, never in the code
need = sorted({it.get("video_path") or f"videos/{it['video_id']}.mp4" for it in sub})
snapshot_download(REPO, repo_type="dataset", allow_patterns=need, local_dir=VIDS, max_workers=8)


def get_video(it: dict) -> str:
    rel = it.get("video_path") or f"videos/{it['video_id']}.mp4"
    return hf_hub_download(REPO, rel, repo_type="dataset", local_dir=VIDS)


# %% 5. Qwen2.5-VL-7B, same settings and prompt as Arms 1-3; the note goes in front of the question
import base64
import io
import time

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

MID = "Qwen/Qwen2.5-VL-7B-Instruct"
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MID, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
).eval()
processor = AutoProcessor.from_pretrained(MID)


def frames_of(path: str, n: int = 32) -> list:
    return [Image.open(io.BytesIO(base64.b64decode(b))).convert("RGB") for b in sample_frames_uniform(path, n)]


@torch.no_grad()
def ask_qwen(it: dict, frames: list, note: str = None) -> str:
    system, user = build_prompt(it)
    if note:
        user = note + "\n\n" + user
    msgs = [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": [{"type": "image"} for _ in frames] + [{"type": "text", "text": user}]},
    ]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=frames, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=get_max_tokens(it["format"]), do_sample=False)
    return processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


# %% 6. Ask Qwen (resumable). Set N: 1 -> 5 -> 50 -> 274
N = 1
done = set()
if os.path.exists(OUT4):
    for line in open(OUT4):
        try:
            done.add(json.loads(line)["qa_id"])
        except json.JSONDecodeError:
            pass
todo = [it for it in sub[:N] if it["qa_id"] not in done]
print(f"{len(done)} already saved, {len(todo)} to run")
t_stage = time.time()
for i, it in enumerate(todo, 1):
    t0, frames, raw, pred, err = time.time(), [], None, None, None
    note = notes4.get(it["qa_id"])
    try:
        frames = frames_of(get_video(it))
        raw = ask_qwen(it, frames, note=note)
        pred = extract(raw, it["format"])
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    gold = str(it["correct_answer"])
    rec = {"qa_id": it["qa_id"], "video_id": it["video_id"], "dim": it["metadata"]["dim"], "format": it["format"],
           "question": it["question"], "has_note": note is not None, "note": note, "raw": raw, "pred": pred,
           "gold": gold, "correct": pred == gold, "n_frames": len(frames),
           "seconds": round(time.time() - t0, 1), "error": err}
    with open(OUT4, "a") as f:
        f.write(json.dumps(rec) + "\n")
    if i % 10 == 0 or i == len(todo):
        per = (time.time() - t_stage) / i
        print(f"  {i}/{len(todo)} done, {per:.1f} s each, about {per * (len(todo) - i) / 60:.0f} min left")

# %% 7. Arm 4 vs Arms 1-3 on the same test questions: Wilson intervals and McNemar's exact test
import pandas as pd
from scipy.stats import binomtest

ARMS = ("arm1", "arm2", "arm3", "arm4")
m = pd.read_json(OUT4, lines=True)[["qa_id", "dim", "correct", "pred"]].rename(columns={"correct": "arm4"})
for a in ("arm3", "arm2", "arm1"):
    other = pd.read_json(f"{RES}/{a}.jsonl", lines=True)[["qa_id", "correct"]].rename(columns={"correct": a})
    m = m.merge(other, on="qa_id")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return round(100 * (c - h), 1), round(100 * (c + h), 1)


def mcnemar(a: str, b: str) -> tuple[int, int, float]:
    fixed, broken = int((~m[a] & m[b]).sum()), int((m[a] & ~m[b]).sum())
    return fixed, broken, (binomtest(fixed, fixed + broken, 0.5).pvalue if fixed + broken else 1.0)


print(len(m), "test questions answered by all arms")
for a in ARMS:
    k = int(m[a].sum())
    print(f"{a}: {100 * k / len(m):.1f}%  (95% CI {wilson(k, len(m))})")
print(m.groupby("dim")[list(ARMS)].mean().mul(100).round(1).join(m.groupby("dim").size().rename("n")))
for a in ("arm3", "arm2", "arm1"):
    fixed, broken, p = mcnemar(a, "arm4")
    print(f"{a} -> arm4: fixed {fixed}, broken {broken}, McNemar exact p = {p:.3g}")
print("unreadable:", int(m["pred"].isna().sum()))
