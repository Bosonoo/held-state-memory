# Held-State Memory

**Transcript-free, fixed-size persistent memory for frozen language models** — an open research project by **Bosonoo** under GNU AGPL-3.0.

Instead of storing chat transcripts or stuffing growing text summaries into prompts, a user's persistent state lives in $M$ compact vectors ($S \in \mathbb{R}^{M \times d}$, ~128 KB for $M=16, d=2048$). Questions are strictly **read-only** (preventing access drift), and writes occur only via a learned per-slot gate $S \leftarrow (1 - g) S + g C$ committed atomically at session end.

> **Base Model Notice (Not Included):** No pretrained model weights or third-party checkpoints are included in this repository. All benchmarks were tested locally and offline using **Liquid AI's `LFM3-Omni-2B`** (downloaded separately under the [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-Omni-2B)), kept 100% frozen.

---

## Headline Results

### 1. Multi-Session Retention (T2), Fact Overwrites (T3), and Abstention (T6)

Evaluating V1 (trained only on single-session T1) zero-shot revealed a critical failure mode: a single-session GRU gate trivially overwrites its entire slot state every commit — scoring `100%` on T1 and T3 while **catastrophically forgetting** prior sessions (`5.7%` after 3 wiped sessions) and **confidently hallucinating** (`74.3%`) on unstated facts.

Fine-tuning **V2** for 450 steps (~11.5 min on a single RTX 4080, base model 100% frozen) jointly on multi-session retention (2–5 sessions), fact overwrites, and unstated-fact abstention transformed all three benchmarks — including **zero-shot extrapolation to 10 wiped sessions (2× beyond the training horizon)** inside the same fixed 128 KB latent state ([results/t2_t3_t6_v1_t1_only.json](results/t2_t3_t6_v1_t1_only.json), [results/t2_t3_t6_v2.json](results/t2_t3_t6_v2.json)):

| Arena Benchmark (`n = 35`, Unseen Held-Out Phrasings, Transcript Wiped After Every Session) | V1 (T1-Only) | **V2 (Multi-Session + Overwrite + Abstain)** | Delta |
|---|---:|---:|---:|
| **T1 — Single-Session Recall** | 100.0% | **94.3%** | -5.7% |
| **T2 — 3 Wiped Sessions** (earlier-session retention) | 5.7% | **82.9%** | **+77.2%** |
| **T2 — 6 Wiped Sessions** (extrapolation beyond train horizon) | 14.3% | **85.7%** | **+71.4%** |
| **T2 — 10 Wiped Sessions** (2× beyond max train horizon) | 20.0% | **88.6%** | **+68.6%** |
| **T3 — Fact Overwrite** (new value recalled) | 100.0% | **97.1%** | -2.9% |
| **T3 — Fact Overwrite** (stale old value hallucinated) | 0.0% | **0.0%** | 0.0% |
| **T6 — Abstention on Unstated Facts** (*"I don't remember you mentioning that."*) | 0.0% | **91.4%** | **+91.4%** |
| **T6 — Confident Hallucination on Unstated Facts** | 74.3% | **8.6%** | **-65.7%** |

*Honest notes:*
- On V2, even rare misses on multi-session queries tend to gracefully abstain (*"I don't remember you mentioning that."*) rather than fabricate a plausible value.
- All results above are on synthetic personal-fact schemas with held-out unseen phrasings (`n = 35` per task); open-domain unconstrained conversation memory and larger scale (`50+` sessions, `T4` selective forgetting) remain active research frontiers.

---

### 2. T1 & T5 Benchmark (100 Held-Out Unseen Phrasings vs. Same-Budget Text Notes)

After wiping the Session 1 transcript completely and inserting ~317 tokens of intervening small talk (past `LFM3-Omni-2B`'s 256-token sliding window), 16 held-state memory slots placed before the turn (`place=question`) **outperformed keeping the entire Session 1 transcript in context** and crushed same-budget text notes written by the model itself ([results/t1_t5_summary.json](results/t1_t5_summary.json)):

| Arm | Held-Out Recall (Unseen Phrasings, `n = 100`) | vs. Full-Transcript Ceiling | Stored Transcript |
|---|---:|---:|---|
| Floor (no memory) | 0.0% | — | None |
| Text notes (32-word budget, `notes_32`) | 41.0% | 44.6% | Text summary |
| Text notes (16-word budget, `notes_16`) | 49.0% | 53.3% | Text summary |
| Full-transcript ceiling (Session 1 in prompt) | 92.0% | 100.0% | Full chat log |
| Held-State 16 slots, once at start (`place=start`, 600 steps) | 41.0% | 44.6% | **None (128 KB)** |
| **Held-State 16 slots, before turn (`place=question`, 1,500 steps)** | **99.0%** | **107.6%** | **None (128 KB)** |

**Why placement matters on hybrid architectures:** `LFM3-Omni-2B` has only 6 full-attention layers mixed with 5 sliding-window (256-token) and 13 short-convolution layers. Placing memory vectors right before the user's question (`place=question`) keeps them inside every sliding-window and short-conv layer's receptive field without modifying a single base model weight.

---

## Arena Ladder (`T1`–`T6`)

- **T1 (Single-session recall, unseen phrasings):** **PASS** (`99.0%` V1 / `94.3%` V2 vs. `92.0%` full-transcript ceiling).
- **T5 (Honest bar vs. same-budget text notes):** **PASS** (`99.0%` vs. `49.0%` `notes_16`).
- **T2 (Multi-session retention across 3, 6, and 10 wiped sessions):** **PASS** (`82.9%` / `85.7%` / `88.6%` V2 vs. `5.7%` / `14.3%` / `20.0%` V1).
- **T3 (Fact overwrites / updates — new value beats stale value):** **PASS** (`97.1%` new value recalled, `0.0%` stale bleed).
- **T6 (Abstention / calibration — declining instead of hallucinating unstated facts):** **PASS** (`91.4%` honest abstention vs. `0.0%` V1; hallucinations cut from `74.3%` to `8.6%`).
- **Next frontier (`T4` & open-domain):** Selective deletion (*"forget my old address"*), 50+ session stress tests, and unconstrained conversational facts.

---

## Repository Layout

```text
held_state.py                    Core HeldState module (reader, writer, per-slot gate) + T1/T5 benchmark
memory_store.py                  Crash-proof, versioned atomic state persistence (write .tmp -> fsync -> replace)
arena_t2_t3_t6.py                Multi-session retention (T2), fact overwrites (T3), and abstention (T6) arena & V2 trainer
results/
  t1_t5_summary.json             T1 & T5 benchmark summary (n=100 unseen phrasings)
  t2_t3_t6_v1_t1_only.json       V1 zero-shot baseline on T1/T2/T3/T6
  t2_t3_t6_v2.json               V2 trained results on T1/T2(3/6/10)/T3/T6
LICENSE                          GNU Affero General Public License v3.0 (AGPL-3.0)
```

Related hardware/embodied AI repository: **[Bosonoo/hybrid-circuit-ai](https://github.com/Bosonoo/hybrid-circuit-ai)** (analog circuit neural network + ULX3S FPGA bridge + native Layer-14 liquid circuit + physical circuit brushwork).

---

## Quick Start

Point `LFM3_MODEL_DIR` to your local `LFM3-Omni-2B` folder (or pass `--model-dir`), then run:

```bash
# Train & evaluate V1 (T1 / T5)
python held_state.py train --place question --steps 1500
python held_state.py test --place question --phrasings heldout --n 100

# Benchmark V1 zero-shot on T2 / T3 / T6
python arena_t2_t3_t6.py eval --weights parts/held_state_question.safetensors --tag v1_t1_only --n 35

# Train & evaluate V2 (T1 + T2 multi-session + T3 overwrite + T6 abstention)
python arena_t2_t3_t6.py train --init parts/held_state_question.safetensors --steps 450 --lr 3e-4 --n 35
```
