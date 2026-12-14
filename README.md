# Learning What to Remember: A Probability-Based Memory for Video Language Models

CSC 4444 Artificial Intelligence, final project. Gaurang Chauhan, Louisiana State University, December 2026.

Video language models often lose track of an object once it is hidden. This project gives an unchanged
open-source model a memory: a tracker follows the object, and a probability-based memory layer writes a short
note about what happened while the object was unseen. The model reads the note together with the same 32 frames.

![The Kalman filter during a gap](reports/figures/kalman_filter.gif)

*The Kalman filter in `memory.py` follows a person behind a cabinet (simulated scene). While hidden, it can only
predict, so its uncertainty grows; the person comes back inside the prediction and is accepted as the same one.*

![The memory layer on one gap](reports/figures/memory_layer.gif)

*The memory layer on one gap. The forward belief only fades while the object is unseen; once it is seen again,
the backward pass revises the gap, and the mean over the gap gives the verdict in the note.*

**Step through both figures with a slider:** https://gaurang25-hub.github.io/video-memory-layer/

The full write-up is in [`reports/CSC4444_report.pdf`](reports/CSC4444_report.pdf).

## How One Question Is Answered

```mermaid
flowchart LR
    V[Video] --> D[Grounding DINO<br/>finds the object]
    Q[Question about one object] --> D
    D --> S[SAM 2.1<br/>follows it frame by frame]
    S --> M[Memory layer<br/>forward pass, identity test,<br/>backward pass]
    M --> N[Short note<br/>in plain text]
    N --> W[Qwen2.5-VL-7B<br/>unchanged]
    V -- the same 32 frames --> W
    Q --> W
    W --> A[Answer]
```

No model is trained or fine-tuned. Three numbers of the memory layer are learned from data.

## The Four Experiments

Qwen always sees the same 32 frames and the same TOC-Bench prompt. Only the note changes.

| Arm | What Qwen gets with the 32 frames | Memory numbers |
|---|---|---|
| 1 | no note (baseline) | none |
| 2 | note from tracking the same 32 frames | set by hand |
| 3 | note from dense tracking (about 4 frames per second) | set by hand |
| 4 | note from dense tracking | learned on the development half |

## Results

Accuracy on the 274 held-out test questions (the learning never saw them):

| | Arm 1 | Arm 2 | Arm 3 | Arm 4 |
|---|---|---|---|---|
| All (274) | 29.9% | 52.2% | 50.0% | **52.9%** |
| 95% interval | 24.8–35.6 | 46.3–58.0 | 44.1–55.9 | 47.0–58.7 |
| Count (87) | 1.1% | 21.8% | 18.4% | 23.0% |
| Exist (109) | 45.9% | 70.6% | 69.7% | 70.6% |
| Blocked or left (67) | 38.8% | 61.2% | 58.2% | 62.7% |
| Same one (11) | 45.5% | 54.5% | 54.5% | 54.5% |

- **A note helps.** It nearly doubles Qwen's accuracy (29.9% to 52.2% on the test half).
- **More tracker frames did not help.** Arm 3 is not better than Arm 2.
- **Learning the numbers helps a little.** Compared with Arm 3, Arm 4 fixes 10 questions and breaks 2
  (McNemar's exact test, p = 0.039). The gain is small, and Arm 4 is level with Arm 2.
- **Most remaining mistakes start before Qwen reads the note.** Of the 129 wrong answers, 91% go wrong in the
  tracker or in the note.

Every number in the report's tables is in [`reports/results/tables.json`](reports/results/tables.json), and the
per-question results of all four arms and the ablation are next to it (question text removed).

## Repository Structure

```text
video-memory-layer/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── docs/
│   └── index.html            interactive figures (GitHub Pages)
├── src/
│   └── video_memory/
│       ├── config.py         paths, seed, search grids, learned numbers
│       ├── memory.py         the memory layer: Kalman filter, forward pass, identity test, backward pass, note
│       ├── score.py          reads a note literally and checks it against the answer key
│       ├── loading.py        loading shared by the CPU steps
│       ├── split.py          development and test halves, split by video
│       ├── development.py    u by maximum likelihood, grid search for r_mid and r_edge, identity check
│       ├── ablation.py       one part switched off at a time (notes on the CPU, Qwen on the GPU)
│       ├── test.py           Arm 4 on the test half: Wilson intervals and McNemar's tests
│       └── error_analysis.py where each wrong Arm 4 answer broke first
└── reports/
    ├── CSC4444_report.pdf
    ├── figures/
    └── results/
```

## How to Run It

```bash
pip install -r requirements.txt
export PYTHONPATH=src
export TOC_RES=/path/to/results      # the saved tracks and notes of Arms 2 and 3
python -m video_memory.split
python -m video_memory.development
python -m video_memory.ablation
python -m video_memory.error_analysis   # needs arm4.jsonl from test.py
```

`test.py` runs on Google Colab with one NVIDIA L4 (about 40 minutes); its cells are marked with `# %%`.
Run from the saved tracks, `split`, `development` and the CPU part of `ablation` reproduce the numbers in the
report. Arms 1 to 3 (tracking and the first notes) were built for an earlier course project; here they serve
as baselines, and everything from the development/test split onward is new.

## Data and Models

- **Benchmark:** TOC-Bench. This project uses 550 of its questions on 520 videos. The videos, questions and
  answer key are not in this repository; the code downloads them from the benchmark's own release.
- **Models:** Grounding DINO, SAM 2.1 and Qwen2.5-VL-7B-Instruct, all open source and unchanged.
- **Hugging Face token:** asked for in a login box, never written in the code.

## Acknowledgements

This project builds on open work by others; full references are in the report.

- [TOC-Bench](https://github.com/cjzcjz666/toc_bench): the benchmark, its prompts and its answer key
- [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO): finds the object named in the question
- [SAM 2](https://github.com/facebookresearch/sam2): follows the object through the video
- [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct): the video language model that answers

## Code and AI Use

I come from a mathematics background. The idea, the method, the mathematics and the experiments are my design, and
I ran every experiment myself.

The implementation is heavily AI-assisted: I described what each step should do, and Claude (Anthropic) wrote the
code from my descriptions and debugged it with me. The two animations and the interactive page were made the same
way, from my description of what they should show.

The layout of the code (a `src/` package, `config.py`, a split with a leakage check, small documented functions
with a `main()`) follows my earlier project, [softball-xrv](https://github.com/Gaurang25-hub/softball-xrv).

## Disclosure

I used Claude (Anthropic) as an assistant to help organize my thoughts and my methodology, to write and debug the
code wherever I struggled, and to turn my notes and ideas into the report, including its structure, wording and
grammar.

## License

MIT. See [`LICENSE`](LICENSE).
