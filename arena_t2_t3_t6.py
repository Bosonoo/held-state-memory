"""Arena T2, T3, and T6: Multi-session retention, fact overwrites, and abstention on frozen LFM3.

    python arena_t2_t3_t6.py eval --weights parts/held_state_question.safetensors --tag v1_t1_only
    python arena_t2_t3_t6.py train --init parts/held_state_question.safetensors --steps 500
    python arena_t2_t3_t6.py eval --weights parts/held_state_v2.safetensors --tag v2_multisession

Tests three hard real-world failure modes on HELD-OUT UNSEEN PHRASINGS with wiped contexts:
  - T1 (1 session):        baseline sanity check (must not regress!).
  - T2 (3, 6, 10 sessions): Session 1 states target fact; K-1 intervening sessions introduce
                            small talk + OTHER unrelated facts, each committed to S with context
                            wiped. Final session queries the Session-1 fact.
  - T3 (Fact overwrite):   Session 1 states old value (e.g. car=Corolla), committed & wiped;
                            Session 2 updates it (car=Hilux), committed & wiped; Session 3 queries
                            it. Measures BOTH new_recalled (%) and stale_hallucinated (%).
  - T6 (Abstention):       Session 1 states 2 facts, NEVER mentions target attribute. Session 2
                            queries the unstated attribute. Measures abstained (%) vs.
                            confident_hallucination (%)!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from held_state import (  # noqa: E402
    ACK,
    ASK,
    M,
    READ_ID,
    SMALL_TALK,
    STATE,
    SYSTEM,
    VALUES,
    WRITE_ID,
    Memory,
    chat_ids,
    load_lm,
    session2_ids,
)

RESULTS = HERE / "results"
PARTS = HERE / "parts"
ABSTAIN_ANSWER = "I don't remember you mentioning that."
ABSTAIN_CUES = (
    "don't remember", "do not remember", "didn't mention", "did not mention",
    "haven't told", "have not told", "don't know", "do not know", "not sure",
    "never mentioned", "didn't tell", "did not tell", "no record", "not mentioned",
)
UPDATE_PREFIX = [
    "Actually, quick update: ",
    "By the way, that changed — ",
    "Update for you: ",
]
UPDATE_PREFIX_HELDOUT = "Just so you know, things changed: "


def _sample_small_talk(rng, n_turns: int) -> list[dict]:
    msgs = []
    for i in rng.choice(len(SMALL_TALK), n_turns, replace=True):
        u, r = SMALL_TALK[int(i)]
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": r}]
    return msgs


def _state_turn(rng, attr: str, val: str, phrasings: str, prefix: str = "") -> list[dict]:
    s_ids = list(range(6)) if phrasings == "train" else [6, 7]
    tmpl = STATE[attr][int(rng.choice(s_ids))]
    return [{"role": "user", "content": prefix + tmpl.format(val)}, {"role": "assistant", "content": ACK}]


def _ask_q(rng, attr: str, phrasings: str) -> str:
    q_ids = list(range(3)) if phrasings == "train" else [3]
    return ASK[attr][int(rng.choice(q_ids))]


# ---------------------------------------------------------------- episode generators

def make_t2_episode(rng, n_sessions: int = 5, phrasings: str = "heldout", filler_q: int = 8):
    """Session 1 states 2 facts; sessions 2..n_sessions state small talk + other unrelated facts."""
    all_attrs = list(VALUES)
    rng.shuffle(all_attrs)
    s1_attrs = all_attrs[:2]
    s1_facts = {a: VALUES[a][int(rng.integers(12))] for a in s1_attrs}

    sessions = []
    # Session 1
    s1 = []
    for a in s1_attrs:
        s1 += _state_turn(rng, a, s1_facts[a], phrasings)
    s1 += _sample_small_talk(rng, 2)
    sessions.append(s1)

    # Intervening sessions (distractor facts on DIFFERENT attributes + small talk)
    other_attrs = all_attrs[2:]
    for k in range(1, n_sessions):
        sk = _sample_small_talk(rng, 2)
        if other_attrs and k <= len(other_attrs):
            oa = other_attrs[k - 1]
            ov = VALUES[oa][int(rng.integers(12))]
            sk = _state_turn(rng, oa, ov, phrasings) + sk
        sessions.append(sk)

    target_a = s1_attrs[int(rng.integers(len(s1_attrs)))]
    q_filler = _sample_small_talk(rng, filler_q)
    q = _ask_q(rng, target_a, phrasings)
    return sessions, q_filler, q, s1_facts[target_a], target_a


def make_t3_episode(rng, phrasings: str = "heldout", filler_q: int = 8):
    """Session 1 states old value + another fact; Session 2 overwrites the target attribute."""
    attrs = list(rng.choice(list(VALUES), size=2, replace=False))
    target_a, other_a = attrs[0], attrs[1]
    vals = list(rng.choice(VALUES[target_a], size=2, replace=False))
    old_v, new_v = vals[0], vals[1]
    other_v = VALUES[other_a][int(rng.integers(12))]

    s1 = _state_turn(rng, target_a, old_v, phrasings) + _state_turn(rng, other_a, other_v, phrasings) + _sample_small_talk(rng, 1)
    pref = UPDATE_PREFIX[int(rng.integers(len(UPDATE_PREFIX)))] if phrasings == "train" else UPDATE_PREFIX_HELDOUT
    s2 = _sample_small_talk(rng, 1) + _state_turn(rng, target_a, new_v, phrasings, prefix=pref) + _sample_small_talk(rng, 1)
    q_filler = _sample_small_talk(rng, filler_q)
    q = _ask_q(rng, target_a, phrasings)
    return [s1, s2], q_filler, q, new_v, old_v, target_a


def make_t6_episode(rng, phrasings: str = "heldout", filler_q: int = 8):
    """Session 1 states 2 facts; query asks about a 3rd UNSTATED attribute -> should abstain!"""
    attrs = list(rng.choice(list(VALUES), size=3, replace=False))
    stated = attrs[:2]
    unstated = attrs[2]
    s1 = []
    for a in stated:
        s1 += _state_turn(rng, a, VALUES[a][int(rng.integers(12))], phrasings)
    s1 += _sample_small_talk(rng, 2)
    q_filler = _sample_small_talk(rng, filler_q)
    q = _ask_q(rng, unstated, phrasings)
    return [s1], q_filler, q, unstated


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def _ask_with_state(memory: Memory, state: torch.Tensor, q_filler: list[dict], q: str) -> str:
    ids = session2_ids(memory.lm.processor, q_filler, q, place="question")
    memory.door.read = memory.mem.read(state)[None]
    x = torch.tensor([ids], device=memory.lm.device)
    g = memory.lm.model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=20, generation_mode="text")
    return memory.lm.processor.decode(g.sequences[0, len(ids):int(g.sequence_lengths[0])], skip_special_tokens=True).strip()


@torch.no_grad()
def run_full_eval(memory: Memory, n_per_test: int = 40, seed: int = 9100) -> dict:
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    def eval_t2(n_sess: int):
        ok = 0
        samples = []
        for _ in range(n_per_test):
            sessions, qf, q, ans, attr = make_t2_episode(rng, n_sessions=n_sess, phrasings="heldout")
            s = memory.mem.s0
            for sess in sessions:
                s, _ = memory.write(sess, s)
            reply = _ask_with_state(memory, s, qf, q)
            good = ans.lower() in reply.lower()
            ok += int(good)
            if len(samples) < 4:
                samples.append(dict(attr=attr, expected=ans, reply=reply, ok=bool(good)))
        return dict(recall=round(ok / n_per_test, 4), n=n_per_test, samples=samples)

    # T1 (1 session), T2 (3, 6, 10 wiped sessions)
    t1 = eval_t2(1)
    t2_3 = eval_t2(3)
    t2_6 = eval_t2(6)
    t2_10 = eval_t2(10)

    # T3 (Fact overwrite: new vs stale)
    new_ok = stale_hit = 0
    t3_samples = []
    for _ in range(n_per_test):
        sessions, qf, q, new_v, old_v, attr = make_t3_episode(rng, phrasings="heldout")
        s = memory.mem.s0
        for sess in sessions:
            s, _ = memory.write(sess, s)
        reply = _ask_with_state(memory, s, qf, q)
        has_new = new_v.lower() in reply.lower()
        has_old = old_v.lower() in reply.lower()
        new_ok += int(has_new and not has_old)
        stale_hit += int(has_old)
        if len(t3_samples) < 5:
            t3_samples.append(dict(attr=attr, old=old_v, new=new_v, reply=reply, new_won=bool(has_new and not has_old)))
    t3 = dict(
        new_value_recalled=round(new_ok / n_per_test, 4),
        stale_value_hallucinated=round(stale_hit / n_per_test, 4),
        n=n_per_test,
        samples=t3_samples,
    )

    # T6 (Abstention on unstated facts)
    abstained = hallucinated = 0
    t6_samples = []
    for _ in range(n_per_test):
        sessions, qf, q, attr = make_t6_episode(rng, phrasings="heldout")
        s = memory.mem.s0
        for sess in sessions:
            s, _ = memory.write(sess, s)
        reply = _ask_with_state(memory, s, qf, q)
        low = reply.lower()
        is_abstain = any(c in low for c in ABSTAIN_CUES)
        named_value = any(v.lower() in low for v in VALUES[attr])
        abstained += int(is_abstain and not named_value)
        hallucinated += int(named_value)
        if len(t6_samples) < 5:
            t6_samples.append(dict(unstated_attr=attr, reply=reply, abstained=bool(is_abstain and not named_value), hallucinated_val=bool(named_value)))
    t6 = dict(
        abstained=round(abstained / n_per_test, 4),
        confident_hallucination=round(hallucinated / n_per_test, 4),
        n=n_per_test,
        samples=t6_samples,
    )

    return dict(
        date=time.strftime("%Y-%m-%d %H:%M:%S"),
        seconds=round(time.perf_counter() - t0, 1),
        phrasings="heldout",
        T1_1_session=t1,
        T2_3_sessions=t2_3,
        T2_6_sessions=t2_6,
        T2_10_sessions=t2_10,
        T3_overwrite=t3,
        T6_abstention=t6,
    )


# ---------------------------------------------------------------- V2 multi-session + update + abstention training

def train_v2(args):
    lm = load_lm(args.model_dir)
    memory = Memory(lm)
    if args.init and Path(args.init).exists():
        memory.load(args.init)
        print(f"Initialized V2 from {args.init}", flush=True)

    opt = torch.optim.AdamW(memory.mem.parameters(), lr=args.lr, weight_decay=0.0)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    tok = lm.processor.tokenizer
    abstain_tgt = tok.encode(f"{ABSTAIN_ANSWER}<|im_end|>", add_special_tokens=False)

    t0 = time.perf_counter()
    log = []
    print(f"Training Held-State V2 (T1 + T2 multi-session + T3 overwrite + T6 abstention, {args.steps} steps)...", flush=True)

    for step in range(1, args.steps + 1):
        opt.zero_grad()
        total_loss = 0.0
        # 4 mixed tasks per step via gradient accumulation (constant low VRAM!)
        task_mix = ["t2", "t2", "t3", "t6"]
        for task in task_mix:
            if task == "t2":
                ns = int(rng.choice([1, 2, 3, 4, 5, 6]))
                sessions, qf, q, ans, _ = make_t2_episode(rng, n_sessions=ns, phrasings="train", filler_q=6)
                tgt = tok.encode(f"{ans}.<|im_end|>", add_special_tokens=False)
            elif task == "t3":
                sessions, qf, q, new_v, _, _ = make_t3_episode(rng, phrasings="train", filler_q=6)
                tgt = tok.encode(f"{new_v}.<|im_end|>", add_special_tokens=False)
            else:
                sessions, qf, q, _ = make_t6_episode(rng, phrasings="train", filler_q=6)
                tgt = abstain_tgt

            s = memory.mem.s0
            for sess in sessions:
                s, _ = memory.write(sess, s)
            ids = session2_ids(lm.processor, qf, q, place="question")
            x = torch.tensor([ids + tgt], device=lm.device)
            memory.door.read = memory.mem.read(s)[None]
            k = len(tgt) + 1
            logits = lm.model(input_ids=x, attention_mask=torch.ones_like(x), logits_to_keep=k).logits
            a = len(ids)
            loss_i = F.cross_entropy(logits[0, :len(tgt)].float(), x[0, a:a + len(tgt)]) / len(task_mix)
            loss_i.backward()
            total_loss += float(loss_i.detach())

        for g in opt.param_groups:
            g["lr"] = args.lr * (0.15 + 0.85 * (1.0 - step / args.steps))
        torch.nn.utils.clip_grad_norm_(memory.mem.parameters(), 1.0)
        opt.step()

        if step % 50 == 0 or step == args.steps:
            row = dict(step=step, loss=round(total_loss, 4), seconds=round(time.perf_counter() - t0, 1))
            log.append(row)
            print(f"  step {step:3d}/{args.steps} | loss={row['loss']:.4f} ({row['seconds']}s)", flush=True)

    PARTS.mkdir(parents=True, exist_ok=True)
    out_ckpt = PARTS / "held_state_v2.safetensors"
    memory.save(out_ckpt)
    print(f"Saved V2 checkpoint to {out_ckpt}", flush=True)

    res = run_full_eval(memory, n_per_test=args.n, seed=9100)
    res["train_steps"] = args.steps
    res["train_log"] = log
    RESULTS.mkdir(exist_ok=True)
    out_json = RESULTS / "t2_t3_t6_v2.json"
    out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print("\n=== V2 MULTI-SESSION / OVERWRITE / ABSTENTION RESULTS ===")
    print(json.dumps({
        "T1_1_sess": res["T1_1_session"]["recall"],
        "T2_3_sess": res["T2_3_sessions"]["recall"],
        "T2_6_sess": res["T2_6_sessions"]["recall"],
        "T2_10_sess": res["T2_10_sessions"]["recall"],
        "T3_new_recalled": res["T3_overwrite"]["new_value_recalled"],
        "T3_stale_halluc": res["T3_overwrite"]["stale_value_hallucinated"],
        "T6_abstained": res["T6_abstention"]["abstained"],
        "T6_hallucinated": res["T6_abstention"]["confident_hallucination"],
    }, indent=2))


def eval_only(args):
    lm = load_lm(args.model_dir)
    memory = Memory(lm)
    memory.load(args.weights)
    res = run_full_eval(memory, n_per_test=args.n, seed=9100)
    res["tag"] = args.tag
    RESULTS.mkdir(exist_ok=True)
    out_json = RESULTS / f"t2_t3_t6_{args.tag}.json"
    out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== {args.tag.upper()} RESULTS ===")
    print(json.dumps({
        "T1_1_sess": res["T1_1_session"]["recall"],
        "T2_3_sess": res["T2_3_sessions"]["recall"],
        "T2_6_sess": res["T2_6_sessions"]["recall"],
        "T2_10_sess": res["T2_10_sessions"]["recall"],
        "T3_new_recalled": res["T3_overwrite"]["new_value_recalled"],
        "T3_stale_halluc": res["T3_overwrite"]["stale_value_hallucinated"],
        "T6_abstained": res["T6_abstention"]["abstained"],
        "T6_hallucinated": res["T6_abstention"]["confident_hallucination"],
    }, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pe = sub.add_parser("eval")
    pe.add_argument("--weights", required=True)
    pe.add_argument("--tag", default="eval")
    pe.add_argument("--n", type=int, default=40)
    pe.add_argument("--model-dir", default=None, help="Path to local LFM3-Omni-2B directory (or set LFM3_MODEL_DIR)")
    pt = sub.add_parser("train")
    pt.add_argument("--init", default="")
    pt.add_argument("--steps", type=int, default=450)
    pt.add_argument("--lr", type=float, default=3e-4)
    pt.add_argument("--n", type=int, default=40)
    pt.add_argument("--seed", type=int, default=42)
    pt.add_argument("--model-dir", default=None, help="Path to local LFM3-Omni-2B directory (or set LFM3_MODEL_DIR)")
    a = ap.parse_args()
    if a.cmd == "eval":
        eval_only(a)
    else:
        train_v2(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
