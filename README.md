# Held-State Memory

**Transcript-free, fixed-size persistent memory for frozen language models** — an open research project by **Bosonoo** under GNU AGPL-3.0.

Instead of storing chat transcripts or stuffing growing text summaries into prompts, a user's persistent state lives in $M$ compact vectors ($S \in \mathbb{R}^{M \times d}$, ~128 KB for $M=16, d=2048$). Questions are strictly **read-only** (preventing access drift), and writes occur only via a learned per-slot gate $S \leftarrow (1 - g) S + g C$ committed atomically at session end.

> **Base Model Notice (Not Included):** No pretrained model weights or third-party checkpoints are included in this repository. All benchmarks were tested locally and offline using **Liquid AI's `LFM3-Omni-2B`** (downloaded separately under the [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-Omni-2B)), kept 100% frozen.

---

## Key Result: T1 & T5 Benchmark (100 Held-Out Unseen Phrasings)

After wiping the Session 1 transcript completely and inserting ~317 tokens of intervening small talk (past `LFM3-Omni-2B`'s 256-token sliding window), 16 held-state memory slots placed before the turn (`place=question`) **outperformed keeping the entire Session 1 transcript in context** and crushed same-budget text notes written by the model itself ([results/t1_t5_summary.json](results/t1_t5_summary.json)):

| Arm | Held-Out Recall (Unseen Phrasings) | vs. Full-Transcript Ceiling | Stored Transcript |
|---|---:|---:|---|
| Floor (no memory) | 0.0% | — | None |
| Text notes (32-word budget, `notes_32`) | 41.0% | 44.6% | Text summary |
| Text notes (16-word budget, `notes_16`) | 49.0% | 53.3% | Text summary |
| Full-transcript ceiling (Session 1 in prompt) | 92.0% | 100.0% | Full chat log |
| Held-State 16 slots, once at start (`place=start`, 600 steps) | 41.0% | 44.6% | **None (128 KB)** |
| **Held-State 16 slots, before turn (`place=question`, 1,500 steps)** | **99.0%** | **107.6%** | **None (128 KB)** |

---

## Arena Ladder (`T1`–`T6`)

- **T1 (Single-session recall, unseen phrasings):** **PASS (`99.0%` vs. `92.0%` ceiling).**
- **T5 (Honest bar vs. same-budget text notes):** **PASS (`99.0%` vs. `49.0%` `notes_16`).**
- **T2 (Multi-session retention across 3, 6, and 10 wiped sessions):** Testing in [arena_t2_t3_t6.py](arena_t2_t3_t6.py).
- **T3 (Fact overwrites / updates — new value beats stale value):** Testing in [arena_t2_t3_t6.py](arena_t2_t3_t6.py).
- **T6 (Abstention / calibration — declining instead of hallucinating unstated facts):** Testing in [arena_t2_t3_t6.py](arena_t2_t3_t6.py).

---

## Repository Layout

```text
held_state.py          Core HeldState module (reader, writer, per-slot gate) + T1/T5 benchmark
memory_store.py        Crash-proof, versioned atomic state persistence (write .tmp -> fsync -> replace)
arena_t2_t3_t6.py      Multi-session retention (T2), fact overwrites (T3), and abstention (T6) benchmark & v2 trainer
results/               JSON benchmark reports (t1_t5_summary.json, t2_t3_t6_results.json)
LICENSE                GNU Affero General Public License v3.0 (AGPL-3.0)
```

Related hardware/embodied AI repository: **[Bosonoo/hybrid-circuit-ai](https://github.com/Bosonoo/hybrid-circuit-ai)** (analog circuit neural network + ULX3S FPGA bridge + native Layer-14 liquid circuit).

---

## Quick Start

Point `LFM3_MODEL_DIR` to your local `LFM3-Omni-2B` folder (or pass `--model-dir`), then run:

```bash
python held_state.py train --place question --steps 1500
python held_state.py test --place question --phrasings heldout --n 100
python arena_t2_t3_t6.py eval --weights parts/held_state_question.safetensors
python arena_t2_t3_t6.py train --resume parts/held_state_question.safetensors --steps 600
```
