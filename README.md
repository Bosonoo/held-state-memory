# Held-State Memory

**Transcript-free, fixed-size persistent memory for frozen language models** — an open research project by **Bosonoo** under GNU AGPL-3.0.

Instead of storing chat transcripts or stuffing growing text summaries into prompts, a user's persistent state lives in $M$ compact vectors ($S \in \mathbb{R}^{M \times d}$, ~128 KB for $M=16, d=2048$). **The advantage of held-state memory is constant prompt tokens (`16` read tokens regardless of conversation history), not disk storage size** (128 KB of float vectors is larger on disk than a few lines of plain text). Questions are strictly **read-only** (preventing access drift), and writes occur only via a learned per-slot gate $S \leftarrow (1 - g) S + g C$ committed atomically at session end.

> **Base Model Notice (Not Included):** No pretrained model weights or third-party checkpoints are included in this repository. All experiments were tested locally and offline using **Liquid AI's `LFM3-Omni-2B`** (downloaded separately under the [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-Omni-2B)), kept 100% frozen.
>
> **Evidence Ledger & CI:** Every number below links directly to its committed result file and is indexed in **[EVIDENCE.md](EVIDENCE.md)**. No-GPU scoring, schema-disjointness, and Wilson-CI unit tests run on every push via [GitHub Actions CI](.github/workflows/ci.yml).
>
> **Standalone Clean-Clone Verified:** Cloned fresh from GitHub at `654f27e` and verified end-to-end with both `LFM3_MODEL_DIR` and `--model-dir` ([results/clean_clone_quickstart.json](results/clean_clone_quickstart.json)).

---

## Key Scientific Finding (Hardened Evaluation)

Hardened testing (`n = 200` episodes/test, exact-answer matching, strict any-invented-value hallucination scoring, 95% Wilson CIs) separated what the current linear `HeldState` architecture **can** do from where it **fails**:

1. **Strong closed-set multi-session memory on seen training values:** On the 8 core attributes (`12` values/attr seen during training), converged **V2** achieves **`200/200` (`100.0%`)** exact match at 1 session, **`197/200` (`98.5%`)** exact match across **6 sessions with a real fact in every intervening session**, and **`173/200` (`86.5%`)** strict abstention on unstated facts ([eval_v2_converged_8attr.json](results/hardened/eval_v2_converged_8attr.json)).
2. **Severe collapse on unseen answer values (open-vocabulary failure):** Testing the exact same converged V2 checkpoint on **never-seen values** of those same 8 attributes (e.g., `Bramble`, `Hobart`, `dentist`, `crimson`) drops exact recall from `100.0%` → **`14/200` (`7.0%`)** at 1 session and from `98.5%` → **`4/200` (`2.0%`)** at 6 sessions ([eval_v2_converged_8attr.json](results/hardened/eval_v2_converged_8attr.json)). Meanwhile, the **Full-Transcript Ceiling** on unseen values achieves **`197/200` (`98.5%`)** at `h1` down to **`184/200` (`92.0%`)** at `h12` (`word_match`, [baselines_multisession.json](results/hardened/baselines_multisession.json)).
3. **Same-type distractor vulnerability:** Mentioning another person's fact of the same type (e.g., *"My neighbour's dog is called Rex"*) in Session 2 drops converged V2 exact recall on seen values to **`117/200` (`58.5%`)**, confusing the distractor **`79/200` (`39.5%`)** of the time ([eval_v2_converged_8attr.json](results/hardened/eval_v2_converged_8attr.json)).
4. **From-scratch 32-attribute optimization collapse with 25% abstention:** Training `HeldState` from scratch for `800` steps across **3 independent seeds (`42, 43, 44`)** jointly on 32 attributes (`192` train values) + 25% abstention collapsed into an abstention/attribute-prior local minimum: **`0/600` (`0.0%`)** unseen exact across horizons `1, 3, 5, 8, 12`, **`1/600` (`0.2%`)** at 8 facts, **`0/600`** at 16/24/32 facts, **`0/600`** same-type distractors, **`0/600`** unseen `T3`, and **`366/600` (`61.0%`)** strict abstention ([hardened_summary_3seeds.json](results/hardened/hardened_summary_3seeds.json)); a seen-value diagnostic on `s42` also scored only **`1/60` (`1.7%`)** at `h1` and **`3/60` (`5.0%`)** at `h3` ([diag_seen_values_s42.json](results/hardened/diag_seen_values_s42.json)).

**Takeaway:** A small linear reader/writer (`~8.4M` params) trained on `12` fixed values per attribute acts primarily as a **closed-set slot classifier** rather than a general open-vocabulary copy memory. Making held-state memory genuinely useful in open-domain chat requires training over large open-vocabulary distributions (not fixed 6–12 value lists) and curriculum scheduling so abstention loss does not dominate early training.

---

## 1. Hardened Audit of Converged V2 (`n = 200` / Test, Exact Match, 95% Wilson CIs)

Evaluated on the 8 core attributes (`16` held-out statement + `8` held-out question templates) with strict exact normalized answer matching (no substring matching) and strict any-invented-value hallucination scoring ([results/hardened/eval_v2_converged_8attr.json](results/hardened/eval_v2_converged_8attr.json)):

| Hardened Test (`n = 200`, Held-Out Templates, Converged `held_state_v2`) | Exact `k/n` | Rate | 95% Wilson CI |
|---|---:|---:|---|
| **Seen values — 1 session** (`seen_h1`) | `200/200` | **100.0%** | `[98.1%, 100.0%]` |
| **Seen values — 6 sessions, real fact EVERY session** (`seen_h6`) | `197/200` | **98.5%** | `[95.7%, 99.5%]` |
| **UNSEEN values — 1 session** (`0%` train overlap, `unseen_h1`) | `14/200` | **7.0%** | `[4.2%, 11.4%]` |
| **UNSEEN values — 6 sessions, real fact EVERY session** (`unseen_h6`) | `4/200` | **2.0%** | `[0.8%, 5.0%]` |
| **Same-type distractor (seen values)** — user fact recalled | `117/200` | **58.5%** | `[51.6%, 65.1%]` |
| **Same-type distractor (seen values)** — distractor confused | `79/200` | **39.5%** | `[33.0%, 46.4%]` |
| **Strict T6 abstention** — clean abstention | `173/200` | **86.5%** | `[81.1%, 90.6%]` |
| **Strict T6 hallucination** — **ANY invented value** | `27/200` | **13.5%** | `[9.5%, 18.9%]` |

---

## 2. Frozen 3-Seed Hardened 32-Attribute Suite & Multi-Session Baselines

Code and settings frozen at commit `654f27e` before evaluation. Three independent seeds (`42, 43, 44`) trained from random initialization for `800` steps on `32` attributes (`6` train values/attr, `1–5` session horizon with real facts in every session) and evaluated once (`n = 200` episodes/test/seed = `600` pooled) on **strictly unseen values (`4`/attr, `0%` train overlap)** and held-out templates (`64` statement + `32` question templates) ([hardened_summary_3seeds.json](results/hardened/hardened_summary_3seeds.json), [baselines_multisession.json](results/hardened/baselines_multisession.json)):

### Multi-Session Horizon (`1, 3, 5` In-Dist vs. `8, 12` Beyond-Training; Real Fact Every Session; Unseen Values — Preserved v1 Run `@ 654f27e`)
*(Note: The v1 results below were frozen and executed at commit `654f27e` on `--eval-seed 99000` and are preserved untouched in `results/hardened/`. The three seeds ran on the same 200 episodes, so pooled `k/600` is non-independent. `benchmark_hardened.py` has now been upgraded to v2 — whole-word primary scoring, 32-token answer limit, dev split, 16/64/128-token rolling notes across all 5 tasks, global schema disjointness assertion, and 10k paired bootstrap — ready for v2 runs into `results/hardened_v2/`.)*

| Arm (Scoring) | `h = 1` | `h = 3` | `h = 5` *(max train)* | `h = 8` *(beyond train)* | `h = 12` *(>2× train)* |
|---|---|---|---|---|---|
| **Floor — no memory** (exact / word) | `0/200` (`0.0%`, `[0.0, 1.9]`) | `0/200` (`0.0%`) | `0/200` (`0.0%`) | `0/200` (`0.0%`) | `0/200` (`0.0%`) |
| **Rolling notes, 16-tok budget** (`word_match` / `exact`) | `8/200` (`4.0%`, `[2.0, 7.7]`) / `0/200` | `7/200` (`3.5%`, `[1.7, 7.1]`) / `0/200` | `7/200` (`3.5%`) / `0/200` | `7/200` (`3.5%`) / `0/200` | `7/200` (`3.5%`) / `0/200` |
| **Full-transcript ceiling** (`word_match` / `exact`) | `197/200` (`98.5%`, `[95.7, 99.5]`) / `1/200` | `195/200` (`97.5%`, `[94.3, 98.9]`) / `1/200` | `190/200` (`95.0%`, `[91.0, 97.3]`) / `4/200` | `188/200` (`94.0%`, `[89.8, 96.5]`) / `2/200` | `184/200` (`92.0%`, `[87.4, 95.0]`) / `2/200` |
| **Held-State 32-attr from scratch (3 seeds pooled, exact)** | `0/600` (`0.0%`, `[0.0, 0.6]`) | `0/600` (`0.0%`, `[0.0, 0.6]`) | `0/600` (`0.0%`, `[0.0, 0.6]`) | `0/600` (`0.0%`, `[0.0, 0.6]`) | `0/600` (`0.0%`, `[0.0, 0.6]`) |

*(Note: Stock `LFM3-Omni-2B` replies in full sentences on `full_transcript_ceiling` and `rolling_notes_16`, so whole-word `\b...\b` match is reported alongside bare exact match. On `rolling_notes_16`, LFM3 spent most of the 16-token budget on header boilerplate like `"User's personal facts:"`.)*

### Capacity Curve (`8, 16, 24, 32` Facts into `16` Slots), Age Curve, Distractors, T3 & T6 (3 Seeds Pooled, `n = 600`)

| Hardened Test (`benchmark_hardened.py`, 3 Seeds Pooled, Unseen Values) | Pooled `k/n` | Rate | 95% Wilson CI | Per-Seed Rates (`s42 / s43 / s44`) |
|---|---:|---:|---|---|
| **Recall by session age `0..11` at `h = 12`** | `0/48..0/51` at every age | `0.0%` | `[0.0%, 7.4%]` | `0.0% / 0.0% / 0.0%` |
| **Capacity curve: `8` facts** (`0.5×` slots) | `1/600` | `0.2%` | `[0.0%, 0.9%]` | `0.0% / 0.5% / 0.0%` |
| **Capacity curve: `16 / 24 / 32` facts** (`1× / 1.5× / 2×` slots) | `0/600` each | `0.0%` | `[0.0%, 0.6%]` | `0.0% / 0.0% / 0.0%` |
| **Same-type distractors (unseen)** — exact / confused | `0/600` / `0/600` | `0.0%` / `0.0%` | `[0.0%, 0.6%]` | `0.0% / 0.0% / 0.0%` |
| **T3 fact overwrite (unseen)** — new exact / stale bleed | `0/600` / `0/600` | `0.0%` / `0.0%` | `[0.0%, 0.6%]` | `0.0% / 0.0% / 0.0%` |
| **T6 strict abstention** — clean abstention | `366/600` | `61.0%` | `[57.0%, 64.8%]` | `82.5% / 36.5% / 64.0%` |
| **T6 strict hallucination** — **ANY invented value** | `234/600` | `39.0%` | `[35.2%, 43.0%]` | `17.5% / 63.5% / 36.0%` |

---

## 3. Historical V1 & V2 Prototype Results (Closed-Set 8 Attributes, Seen Values)

Kept for full transparency alongside the hardened findings above:

### T1 & T5 (`100` Episodes Over `16` Held-Out Statement + `8` Question Templates, Seen Values)
2-stage schedule for `place=question`: `600` steps @ `lr=5e-4`, then resumed `+900` steps @ `lr=3e-4` (`1,500` cumulative) ([t1_t5_summary.json](results/t1_t5_summary.json), [t1_t5_question_episodes.json](results/t1_t5_question_episodes.json), [t1_t5_start_episodes.json](results/t1_t5_start_episodes.json)). Re-scored with identical **whole-word matching** across all arms (verified in [tests/test_benchmark_hardened.py](tests/test_benchmark_hardened.py)):

| Arm | Whole-Word Recall (`k/n`) | Bare Exact Match (`k/n`) | Prompt Budget |
|---|---:|---:|---|
| Floor (no memory) | `0/100` (`0.0%`) | `0/100` | `0` extra tokens |
| Text notes (32-word budget, `notes_32`) | `41/100` (`41.0%`) | `0/100` | Up to 32 words |
| Text notes (16-word budget, `notes_16`) | `49/100` (`49.0%`) | `1/100` | Up to 16 words |
| Full-transcript ceiling (Session 1 in prompt) | `92/100` (`92.0%`) | `1/100` | Full Session 1 log |
| Held-State 16 slots, `place=start` (`600` steps) | `41/100` (`41.0%`) | — | `16` read tokens |
| Held-State 16 slots, `place=question` (Stage 1: `600` steps) | `64/100` (`64.0%`) | — | `16` read tokens |
| Held-State 16 slots, `place=question` (`600 + 900 = 1,500` cumulative) | `99/100` (`99.0%`) | `99/100` | `16` read tokens |

*(Note: On the full-transcript ceiling, `92/100` vs `99/100` whole-word, **5 of the 8 full-transcript misses were spelling or word-form differences** — `lasagne` → `Lasagna` ×3, `fishing` → `fish`, `surfing` → `surf`; only 3 were genuine recall misses.)*

### Preliminary V1 vs. V2 Arena (`n = 35`, 1 Seed, Train Horizon `1–6` Sessions, Seen Values)
([t2_t3_t6_v1_t1_only.json](results/t2_t3_t6_v1_t1_only.json), [t2_t3_t6_v2.json](results/t2_t3_t6_v2.json)):
- **V1 (T1-only):** T1 `35/35` (`100.0%`), T2(3) `2/35` (`5.7%`), T2(6) `5/35` (`14.3%`), T2(10) `7/35` (`20.0%`), T3 new `35/35` (`100.0%`) / stale `0/35`, T6 abstain `0/35` (`0.0%`) / list-only halluc `26/35` (`74.3%`, missed out-of-list `"Boon."`).
- **V2 (`450` steps, initialized from V1, train horizon `1–6`):** T1 `33/35` (`94.3%`), T2(3) `29/35` (`82.9%`), T2(6) `30/35` (`85.7%`, in-distribution), T2(10) `31/35` (`88.6%`, sessions 7–10 were small talk only), T3 new `34/35` (`97.1%`) / stale `0/35`, T6 abstain `32/35` (`91.4%`) / list-only halluc `3/35` (`8.6%`).

---

## Repository Layout & Quick Start (Standalone)

```text
attach.py                        Frozen-backbone accessor
lfm3_core.py                     Standalone offline LFM3-Omni-2B loader (--model-dir / LFM3_MODEL_DIR)
held_state.py                    Original linear HeldState module (reader, writer, gate) + T1/T5 benchmark
pointer_state.py                 v2 open-vocabulary SaliencePointerHeldState (2 prefix + 14 token-manifold slots)
memory_store.py                  Crash-proof, versioned atomic state persistence (.tmp -> fsync -> replace)
arena_t2_t3_t6.py                Preliminary 8-attribute T2/T3/T6 trainer & evaluator
benchmark_hardened.py            Hardened v2 32-attribute multi-seed benchmark (whole-word primary, dev split, 16/64/128 notes, 10k paired bootstrap)
run_v2_frozen.py                 One-command clean-tree runner for the frozen v2 3-seed + baselines suite
tests/test_benchmark_hardened.py No-GPU unit tests (T1 re-score, schema disjointness, Wilson CI, T6 cues, pointer CPU check)
requirements.txt                 Standalone Python dependencies (transformers>=5.20.2,<5.40.0)
EVIDENCE.md                      Complete claim -> command -> file -> value -> verdict table
results/                         All committed summaries, episode logs, clean-clone proof & hardened runs
LICENSE                          GNU Affero General Public License v3.0 (AGPL-3.0)
```

```bash
git clone https://github.com/Bosonoo/held-state-memory.git
cd held-state-memory
pip install -r requirements.txt

# Point to your local LFM3-Omni-2B download:
export LFM3_MODEL_DIR=/path/to/LFM3-Omni-2B

# Run no-GPU unit tests:
python tests/test_benchmark_hardened.py

# Run the complete frozen v2 3-seed + all-5-task baselines suite in one command:
python run_v2_frozen.py --model-dir "$LFM3_MODEL_DIR"
```
