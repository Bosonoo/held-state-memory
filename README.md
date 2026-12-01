# Held-State Memory

**Transcript-free, fixed-size persistent memory for frozen language models** — an open research project by **Bosonoo** under GNU AGPL-3.0.

Instead of storing chat transcripts or stuffing growing text summaries into prompts, a user's persistent state lives in $M$ compact vectors ($S \in \mathbb{R}^{M \times d}$, ~128 KB for $M=16, d=2048$). Questions are strictly **read-only** (preventing access drift), and writes occur only via a learned per-slot gate $S \leftarrow (1 - g) S + g C$ committed atomically at session end.

> **Base Model Notice (Not Included):** No pretrained model weights or third-party checkpoints are included in this repository. All experiments were tested locally and offline using **Liquid AI's `LFM3-Omni-2B`** (downloaded separately under the [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-Omni-2B)), kept 100% frozen.
>
> **Evidence Ledger:** Every number below links to its committed file and is indexed in **[EVIDENCE.md](EVIDENCE.md)**.

---

## Preliminary Results (V1 & V2 Prototype Arena)

### 1. T1 & T5 Benchmark (`100` Episodes Over `16` Held-Out Statement + `8` Question Templates)

After wiping the Session 1 transcript completely and inserting ~317 tokens of intervening small talk (past `LFM3-Omni-2B`'s 256-token sliding window), 16 held-state memory slots placed before the turn (`place=question`, trained with a 2-stage schedule: **`600` steps @ `lr=5e-4`**, then resumed **`+900` steps @ `lr=3e-4`** = **`1,500` cumulative steps**) outperformed the full-transcript ceiling and same-budget text notes ([results/t1_t5_summary.json](results/t1_t5_summary.json), full episode rows in [results/t1_t5_question_episodes.json](results/t1_t5_question_episodes.json) and [results/t1_t5_start_episodes.json](results/t1_t5_start_episodes.json)):

| Arm | Recall (`k/n`, `100` Episodes; `16` Held-Out Statement + `8` Question Templates) | vs. Full-Transcript Ceiling | Stored Transcript |
|---|---:|---:|---|
| Floor (no memory) | `0/100` (`0.0%`) | — | None |
| Text notes (32-word budget, `notes_32`) | `41/100` (`41.0%`) | 44.6% | Text summary |
| Text notes (16-word budget, `notes_16`) | `49/100` (`49.0%`) | 53.3% | Text summary |
| Full-transcript ceiling (Session 1 in prompt) | `92/100` (`92.0%`) | 100.0% | Full chat log |
| Held-State 16 slots, once at start (`place=start`, `600` steps) | `41/100` (`41.0%`) | 44.6% | **None (128 KB)** |
| Held-State 16 slots, before turn (`place=question`, Stage 1: `600` steps) | `64/100` (`64.0%`) | 69.6% | **None (128 KB)** |
| **Held-State 16 slots, before turn (`place=question`, `600 + 900 = 1,500` cumulative steps)** | **`99/100` (`99.0%`)** | **107.6%** | **None (128 KB)** |

**Why placement matters on hybrid architectures:** `LFM3-Omni-2B` has only 6 full-attention layers mixed with 5 sliding-window (256-token) and 13 short-convolution layers. Placing memory vectors right before the user's question (`place=question`) keeps them inside every sliding-window and short-conv layer's receptive field without modifying a single base model weight.

---

### 2. Multi-Session Retention (`T2`), Fact Overwrites (`T3`), and Abstention (`T6`) — Preliminary (`n = 35`, 1 Seed)

Evaluating V1 (trained only on single-session `T1`) zero-shot exposed catastrophic multi-session forgetting (`2/35 = 5.7%` at 3 sessions) and confident hallucination on unstated facts (`0/35 = 0.0%` abstained). Fine-tuning **V2** for `450` steps (initialized from V1, sampling **`1–6` sessions** during training) produced the following preliminary results ([results/t2_t3_t6_v1_t1_only.json](results/t2_t3_t6_v1_t1_only.json), [results/t2_t3_t6_v2.json](results/t2_t3_t6_v2.json)):

| Preliminary Arena Test (`n = 35`, `1` Seed, Held-Out Templates, Wiped Contexts) | V1 (T1-Only) | V2 (`450` Steps, Train Horizon `1–6` Sessions) |
|---|---:|---:|
| **T1 — Single-Session Recall** | `35/35` (`100.0%`) | `33/35` (`94.3%`) |
| **T2 — 3 Wiped Sessions** *(in-distribution horizon)* | `2/35` (`5.7%`) | `29/35` (`82.9%`) |
| **T2 — 6 Wiped Sessions** *(in-distribution horizon)* | `5/35` (`14.3%`) | `30/35` (`85.7%`) |
| **T2 — 10 Wiped Sessions** *(note: sessions 7–10 had small talk only, no new facts)* | `7/35` (`20.0%`) | `31/35` (`88.6%`) |
| **T3 — Fact Overwrite (new recalled / stale bleed)** | `35/35` (`100.0%`) / `0/35` (`0.0%`) | `34/35` (`97.1%`) / `0/35` (`0.0%`) |
| **T6 — Abstention on Unstated Facts** | `0/35` (`0.0%`) | `32/35` (`91.4%`) |
| **T6 — Known-List Value Hallucination** *(see caveats below)* | `26/35` (`74.3%`) | `3/35` (`8.6%`) |

### Important Caveats & Hardened Benchmark Roadmap (Queued Next)
An outside code & evidence review identified the following limitations in the preliminary V1/V2 numbers above, which will be addressed in the upcoming hardened benchmark run:
1. **Values seen during training:** V1 and V2 trained and tested on the same 12 values per attribute; a strict disjoint **unseen answer values** split is needed.
2. **Intervening sessions 7–10 were small talk only:** `arena_t2_t3_t6.py` ran out of attributes after 6 intervening sessions, so sessions 7–10 added no new facts. Next: a real fact in **every** intervening session, recall broken down by session age, and horizons truly beyond training.
3. **Capacity curve & same-type distractors:** Not yet tested beyond `8` attributes (`16` slots); next: `8, 16, 24, 32` facts capacity curve + same-type distractor facts.
4. **Multi-session baselines:** Rolling same-budget text notes and full-transcript ceiling are not yet run on the multi-session tests.
5. **Statistical rigor & stricter scoring:** Preliminary V2 used `n = 35`, 1 seed, substring matching, and list-only hallucination checking (missing invented out-of-list values like `"Boon."`). Next: **>= 200 episodes/test, >= 3 independent seeds, 95% Wilson intervals, exact-answer matching, and any-invented-value hallucination scoring**.

---

## Repository Layout

```text
attach.py                        Minimal frozen-backbone accessor (no base weights edited)
lfm3_core.py                     Standalone offline LFM3-Omni-2B loader (supports --model-dir & LFM3_MODEL_DIR)
held_state.py                    Core HeldState module (reader, writer, per-slot gate) + T1/T5 benchmark
memory_store.py                  Crash-proof, versioned atomic state persistence (write .tmp -> fsync -> replace)
arena_t2_t3_t6.py                Preliminary T2/T3/T6 benchmark & V2 trainer
requirements.txt                 Standalone Python dependencies
EVIDENCE.md                      Claim -> command -> result file -> exact value ledger
results/
  t1_t5_summary.json             T1 & T5 benchmark summary (n=100 episodes)
  t1_t5_question_episodes.json   Full 100-episode per-row log (place=question, 1,500 cumulative steps)
  t1_t5_start_episodes.json      Full 100-episode per-row log (place=start, 600 steps)
  t2_t3_t6_v1_t1_only.json       V1 zero-shot preliminary results (n=35)
  t2_t3_t6_v2.json               V2 preliminary results (n=35)
LICENSE                          GNU Affero General Public License v3.0 (AGPL-3.0)
```

Related hardware/embodied AI repository: **[Bosonoo/hybrid-circuit-ai](https://github.com/Bosonoo/hybrid-circuit-ai)**.

---

## Quick Start (Standalone Clone)

```bash
git clone https://github.com/Bosonoo/held-state-memory.git
cd held-state-memory
pip install -r requirements.txt
```

Download `LiquidAI/LFM3-Omni-2B` separately, then set `LFM3_MODEL_DIR` or pass `--model-dir`:

```bash
# Linux/macOS: export LFM3_MODEL_DIR=/path/to/LFM3-Omni-2B
# Windows PS:  $env:LFM3_MODEL_DIR = "C:\path\to\LFM3-Omni-2B"

# 2-stage T1/T5 schedule (600 + 900 = 1,500 cumulative steps)
python held_state.py train --place question --steps 600 --lr 5e-4 --model-dir "$LFM3_MODEL_DIR"
python held_state.py train --place question --resume --steps 900 --lr 3e-4 --model-dir "$LFM3_MODEL_DIR"
python held_state.py test --place question --phrasings heldout --n 100 --model-dir "$LFM3_MODEL_DIR"

# Preliminary T2 / T3 / T6 evaluation & V2 training
python arena_t2_t3_t6.py eval --weights parts/held_state_question.safetensors --tag v1_t1_only --n 35 --model-dir "$LFM3_MODEL_DIR"
python arena_t2_t3_t6.py train --init parts/held_state_question.safetensors --steps 450 --lr 3e-4 --n 35 --model-dir "$LFM3_MODEL_DIR"
```
