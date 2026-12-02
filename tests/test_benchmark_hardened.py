"""No-GPU unit tests for Bosonoo/held-state-memory (run on every push via GitHub Actions CI)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import benchmark_hardened as bh  # noqa: E402
from pointer_state import N_DATA_SLOTS, N_PREFIX, SaliencePointerHeldState  # noqa: E402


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


def test_open_train_pool_zero_overlap():
    """Open-vocabulary training pool has >=1000 values with 0% overlap with dev/unseen and is caught by T6."""
    tot = sum(len(v) for v in bh.OPEN_TRAIN_POOL.values())
    assert tot >= 1000, f"Expected >=1000 open train values, got {tot}"
    dev_all = {v.lower() for sc in bh.SCHEMA.values() for v in sc["dev_vals"]}
    unseen_all = {v.lower() for sc in bh.SCHEMA.values() for v in sc["unseen_vals"]}
    open_all = {v.lower() for vals in bh.OPEN_TRAIN_POOL.values() for v in vals}
    assert not (open_all & dev_all), f"Open train/dev overlap: {open_all & dev_all}"
    assert not (open_all & unseen_all), f"Open train/unseen overlap: {open_all & unseen_all}"
    # Open-train value for asked attribute must count as hallucination even alongside an abstention cue
    r = bh.score_t6_strict("I'm not sure, maybe Barnaby?", "pet")
    assert r["abstained"] is False and r["hallucinated"] is True


def test_salience_pointer_state_cpu_and_safetensors():
    """Pure-CPU test of SaliencePointerHeldState: shapes, free-slot allocation, overwrite+compact, save/load."""
    torch.manual_seed(0)
    d, d_h, d_key = 64, 32, 16
    pad_emb = torch.zeros(d)
    prefix_init = torch.ones(N_PREFIX, d)
    mod = SaliencePointerHeldState(pad_emb, prefix_init, d=d, m_data=N_DATA_SLOTS, d_h=d_h, d_key=d_key)

    s0 = mod.init_state()
    assert s0[0].shape == (N_DATA_SLOTS, d)
    assert s0[1].shape == (N_DATA_SLOTS, d_key)
    assert s0[2].shape == (N_DATA_SLOTS,)
    assert mod.read(s0).shape == (N_PREFIX + N_DATA_SLOTS, d)

    # Test contiguous left-compaction after erasing a middle hole
    sv = pad_emb.unsqueeze(0).repeat(N_DATA_SLOTS, 1)
    sk = torch.zeros(N_DATA_SLOTS, d_key)
    so = torch.zeros(N_DATA_SLOTS)
    sv[0] = 1.0; so[0] = 1.0  # slot 0 occupied
    sv[2] = 2.0; so[2] = 1.0  # slot 2 occupied (slot 1 is an erased hole)
    sv_c, _, so_c = mod._compact_left(sv, sk, so)
    assert torch.allclose(sv_c[0], torch.ones(d)) and torch.allclose(sv_c[1], torch.full((d,), 2.0))
    assert float(so_c.sum()) == 2.0 and float(so_c[2]) == 0.0

    # Test forward update & safetensors checkpoint round-trip + arch autodetect
    e_tok = torch.randn(8, d)
    h_tok = torch.randn(8, d)
    s1, info = mod.update(s0, e_tok, h_tok, hard_eval=True)
    assert s1[0].shape == (N_DATA_SLOTS, d) and info["p_sal"].shape == (8,)

    with tempfile.TemporaryDirectory() as td:
        p_ptr = Path(td) / "ptr.safetensors"
        save_file({k: v.detach().float().cpu().contiguous() for k, v in mod.state_dict().items()}, str(p_ptr))
        assert bh._detect_arch(p_ptr, "auto") == "pointer"
        mod2 = SaliencePointerHeldState(pad_emb, prefix_init, d=d, m_data=N_DATA_SLOTS, d_h=d_h, d_key=d_key)
        mod2.load_state_dict(load_file(str(p_ptr)))
        assert torch.allclose(mod.mem_prefix, mod2.mem_prefix)

        p_lin = Path(td) / "lin.safetensors"
        save_file({"s0": torch.zeros(16, 64), "read.weight": torch.eye(64)}, str(p_lin))
        assert bh._detect_arch(p_lin, "auto") == "linear"


if __name__ == "__main__":
    for fn in (
        test_rescore_committed_t1_log,
        test_schema_integrity_and_disjointness,
        test_wilson_interval_and_paired_bootstrap,
        test_t6_strict_freeform_cues_and_no_false_guesses,
        test_shared_episode_pairing_and_dev_split,
        test_open_train_pool_zero_overlap,
        test_salience_pointer_state_cpu_and_safetensors,
    ):
        fn()
        print(f"PASS  {fn.__name__}")
    print("ALL NO-GPU UNIT TESTS PASSED.")
