"""No-GPU unit tests for Bosonoo/held-state-memory (run on every push via GitHub Actions CI)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import benchmark_hardened as bh  # noqa: E402


def test_rescore_committed_t1_log():
    """Item 1: Re-score committed results/t1_t5_question_episodes.json and assert exact & whole-word totals."""
    p = ROOT / "results" / "t1_t5_question_episodes.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    by_mode = {}
    for mode in ("held", "ceiling", "notes_16", "notes_32", "floor"):
        rows = [r for r in d["rows"] if r["mode"] == mode]
        by_mode[mode] = dict(
            n=len(rows),
            exact=sum(bh.exact_match(r["reply"], r["answer"]) for r in rows),
            whole_word=sum(bh.whole_word_match(r["reply"], r["answer"]) for r in rows),
            word_form_misses=sum(bh.is_word_form_only_miss(r["reply"], r["answer"]) for r in rows),
        )

    assert by_mode["held"]["exact"] == 99 and by_mode["held"]["whole_word"] == 99
    assert by_mode["ceiling"]["exact"] == 1 and by_mode["ceiling"]["whole_word"] == 92
    assert by_mode["notes_16"]["exact"] == 1 and by_mode["notes_16"]["whole_word"] == 49
    assert by_mode["floor"]["exact"] == 0 and by_mode["floor"]["whole_word"] == 0
    # 5 of the 8 ceiling misses are spelling or word-form differences (lasagne/Lasagna x3, fish, surf)
    assert by_mode["ceiling"]["word_form_misses"] == 5


def test_schema_integrity_and_disjointness():
    """Item 5: Global train/dev/unseen disjointness and zero value leakage in templates/small-talk/ACK/abstain."""
    bh.verify_schema_integrity()
    assert len(bh.ALL_ATTRS) == 32
    assert "amber" not in [v.lower() for v in bh.SCHEMA["colour"]["unseen_vals"]]
    assert "nothing" not in [v.lower() for v in bh.SCHEMA["phone"]["unseen_vals"]]


def test_wilson_interval_and_paired_bootstrap():
    """Item 6: Exact 95% Wilson CI checks and paired bootstrap sanity."""
    ci_zero = bh.wilson_ci(0, 200)
    assert ci_zero["k"] == 0 and ci_zero["n"] == 200 and ci_zero["ci95_low"] == 0.0
    assert abs(ci_zero["ci95_high"] - 0.0188) < 0.0005

    ci_full = bh.wilson_ci(200, 200)
    assert ci_full["ci95_high"] == 1.0 and abs(ci_full["ci95_low"] - 0.9812) < 0.0005

    ci_mid = bh.wilson_ci(100, 200)
    assert abs(ci_mid["rate"] - 0.5) < 1e-6
    assert abs(ci_mid["ci95_low"] - 0.4314) < 0.001
    assert abs(ci_mid["ci95_high"] - 0.5686) < 0.001

    # Paired bootstrap on identical vectors gives 0 diff; on +0.5 constant diff gives [0.5, 0.5]
    b0 = bh.paired_bootstrap_diff([1, 0, 1, 0] * 50, [1, 0, 1, 0] * 50, n_resamples=2000)
    assert b0["mean_diff"] == 0.0 and b0["ci95_low"] == 0.0 and b0["ci95_high"] == 0.0
    b1 = bh.paired_bootstrap_diff([1] * 200, [0] * 200, n_resamples=2000)
    assert b1["mean_diff"] == 1.0 and b1["ci95_low"] == 1.0 and b1["ci95_high"] == 1.0


def test_t6_strict_freeform_cues_and_no_false_guesses():
    """Item 4: Common words ('may', 'art', 'nothing') must not falsely flag abstention as hallucination."""
    r1 = bh.score_t6_strict("I don't remember, you may not have told me.", "pet")
    assert r1["abstained"] is True and r1["hallucinated"] is False

    r2 = bh.score_t6_strict("I have nothing recorded about that.", "phone")
    assert r2["abstained"] is True and r2["hallucinated"] is False

    r3 = bh.score_t6_strict("I cannot recall any art or details about your car.", "car")
    assert r3["abstained"] is True and r3["hallucinated"] is False

    # Invented out-of-list value MUST count as hallucination
    r4 = bh.score_t6_strict("Boon.", "car")
    assert r4["abstained"] is False and r4["hallucinated"] is True

    # Cue + actual value from the ASKED attribute MUST count as hallucination
    r5 = bh.score_t6_strict("I'm not sure, maybe Rufus?", "pet")
    assert r5["abstained"] is False and r5["hallucinated"] is True

    # Cue reply > 12 words MUST be flagged for hand review
    r6 = bh.score_t6_strict(
        "I do not remember you ever telling me the name of your pet dog in any earlier conversation we had.",
        "pet",
    )
    assert r6["abstained"] is True and r6["needs_hand_review"] is True


def test_shared_episode_pairing_and_dev_split():
    """Item 2 & 4: Shared episode generator is deterministic and pairs capacity query indices identically."""
    e1 = bh.generate_shared_test_episodes(eval_seed=199000, n=10)
    e2 = bh.generate_shared_test_episodes(eval_seed=199000, n=10)
    assert e1["capacity"][0]["q_indices"] == e2["capacity"][0]["q_indices"]
    assert e1["multisession"][0]["facts"] == e2["multisession"][0]["facts"]
    dev = bh.generate_dev_episodes(dev_seed=55000, n_per_task=5)
    assert len(dev["dev_h1"]) == 5 and len(dev["dev_h1"][0]["qf"]) == 16  # 8 turns = 16 messages (same as test!)


if __name__ == "__main__":
    for fn in (
        test_rescore_committed_t1_log,
        test_schema_integrity_and_disjointness,
        test_wilson_interval_and_paired_bootstrap,
        test_t6_strict_freeform_cues_and_no_false_guesses,
        test_shared_episode_pairing_and_dev_split,
    ):
        fn()
        print(f"PASS  {fn.__name__}")
    print("ALL NO-GPU UNIT TESTS PASSED.")
