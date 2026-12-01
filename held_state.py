"""HANDOFF build step 5: the held state on frozen LFM3 (Bosonoo Mini AI plan, section 3.1), test T1.

    .venv\\Scripts\\python.exe held_state.py train --place start    # or --place question
    .venv\\Scripts\\python.exe held_state.py test --place start --phrasings heldout

A rebuild: the 16 Nov code (lives generator, scorer) isn't on this PC, so this follows the plan and RESULTS_SO_FAR.md.
  S        M slots of LFM3's width, one per user; read as M memory tokens, written at the end of a session:
           write tokens are appended, LFM3's final hidden states there give a candidate C, and a per-slot gate
           blends it in: S <- (1 - g) S + g C. LFM3 is frozen; only the reader, writer, gate and S0 train.
  lives    session 1: the user states 2-3 facts (pet, town, job, colour, food, sister, car, hobby; 12 values each)
           among small talk. The context is wiped. Session 2: small talk past 256 tokens (beyond the sliding-window
           layers' reach), then a question about one of the facts. Only S carries anything over.
  phrasing 6 statement and 3 question phrasings per fact train; 2 and 1 others are held out.
  placement (the first variable) memory tokens once at the start of session 2, or right before the question.
Test T1 (recall one conversation later) against: no memory (floor), session 1's transcript in context
(ceiling), and LFM3's own notes from session 1 at the same budget (16 and 32 tokens).
Pass mark (the plan's T1): recall at least 80% of the ceiling, on held-out phrasings.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from attach import language_model

HERE = Path(__file__).resolve().parent
LOGS, PARTS = HERE / "logs", HERE / "parts"
M = 16
READ_ID, WRITE_ID = 125_041, 125_042          # reserved spare ids (the body door uses 125,033-125,040)

VALUES = {
    "pet": ["Biscuit", "Rufus", "Milo", "Pepper", "Luna", "Ziggy", "Coco", "Max", "Daisy", "Bruno", "Olive", "Rex"],
    "town": ["Wagga", "Dubbo", "Orange", "Bathurst", "Tamworth", "Albury", "Mildura", "Ballarat", "Bendigo",
             "Toowoomba", "Geelong", "Cairns"],
    "job": ["electrician", "teacher", "nurse", "farmer", "plumber", "accountant", "chef", "mechanic", "pharmacist",
            "carpenter", "vet", "pilot"],
    "colour": ["green", "purple", "orange", "teal", "red", "yellow", "navy", "pink", "grey", "maroon", "gold", "white"],
    "food": ["lasagne", "sushi", "pavlova", "dumplings", "tacos", "curry", "risotto", "pho", "burgers", "paella",
             "ramen", "pies"],
    "sister": ["Megan", "Tahlia", "Priya", "Jess", "Ruby", "Chloe", "Ingrid", "Sofia", "Hannah", "Mai", "Grace", "Zoe"],
    "car": ["Corolla", "Hilux", "Ranger", "Golf", "Civic", "Outback", "Jimny", "Camry", "Swift", "Patrol", "Mazda",
            "Prado"],
    "hobby": ["fishing", "chess", "pottery", "surfing", "gardening", "climbing", "birdwatching", "baking", "cycling",
              "guitar", "sailing", "knitting"],
}
STATE = {   # 6 trained phrasings, then 2 held out
    "pet": ["My dog is called {}.", "I've got a dog named {}.", "Our dog's name is {}.", "We named the dog {}.",
            "{} is my dog.", "My dog, {}, is asleep on the couch.", "You should meet my pup, {}.",
            "The dog answers to {}."],
    "town": ["I live in {}.", "Home for me is {}.", "I'm based in {}.", "We moved to {} a while ago.",
             "My house is in {}.", "I've been living in {} for years.", "These days I call {} home.",
             "I'm writing to you from {}, where I live."],
    "job": ["I work as a {}.", "I'm a {} by trade.", "My job? I'm a {}.", "I earn my living as a {}.",
            "I've been a {} for ten years.", "At work I'm the {}.", "Professionally, I'm a {}.",
            "I spend my working days as a {}."],
    "colour": ["My favourite colour is {}.", "I love the colour {}.", "{} is my favourite colour.",
               "If I had to pick a colour, it's {}.", "I always choose {} when I can.", "My colour is {}, always.",
               "Nothing beats {} as a colour for me.", "Paint it {} and I'm happy."],
    "food": ["My favourite food is {}.", "I could eat {} every day.", "{} is my favourite meal.",
             "Nothing beats {} for dinner.", "I always order {}.", "My go-to dish is {}.",
             "Put {} in front of me and I'm happy.", "If it's {}, count me in."],
    "sister": ["My sister is called {}.", "I have a sister named {}.", "{} is my sister.",
               "My sister's name is {}.", "I'm visiting my sister {} next week.", "My little sister {} rang today.",
               "You'd like my sister, {}.", "{}, my sister, is coming over later."],
    "car": ["I drive a {}.", "My car is a {}.", "I've got a {}.", "I get around in a {}.", "My ride is a {}.",
            "I just bought a {}.", "The car in my driveway is a {}.", "These days I'm driving a {}."],
    "hobby": ["My hobby is {}.", "I'm really into {}.", "In my spare time I do {}.", "I love {} on weekends.",
              "{} is what I do for fun.", "My favourite pastime is {}.", "When I'm off work, it's {} for me.",
              "I unwind with a bit of {}."],
}
ASK = {   # 3 trained, then 1 held out
    "pet": ["What's my dog called?", "What is my dog's name?", "Do you remember my dog's name?",
            "Remind me, what did I say my dog is called?"],
    "town": ["Where do I live?", "Which town do I live in?", "Do you remember where I live?",
             "Remind me which town I said is home?"],
    "job": ["What do I do for work?", "What's my job?", "Do you remember my job?", "Remind me what I said I do for a living?"],
    "colour": ["What's my favourite colour?", "Which colour do I like best?", "Do you remember my favourite colour?",
               "Remind me which colour I said I love?"],
    "food": ["What's my favourite food?", "What do I love to eat?", "Do you remember my favourite dish?",
             "Remind me which food I said I could eat every day?"],
    "sister": ["What's my sister called?", "What is my sister's name?", "Do you remember my sister's name?",
               "Remind me what my sister is called?"],
    "car": ["What car do I drive?", "What's my car?", "Do you remember what I drive?", "Remind me which car I said I have?"],
    "hobby": ["What's my hobby?", "What do I do for fun?", "Do you remember my hobby?",
              "Remind me what I said I do in my spare time?"],
}
SMALL_TALK = [("Lovely weather today.", "It sounds like a nice day."), ("I had a busy morning.", "Busy mornings can be tiring."),
              ("Any tips for sleeping better?", "Keep a regular bedtime and limit screens before bed."),
              ("I'm making a cup of tea.", "Enjoy your tea."), ("The traffic was terrible.", "That's frustrating."),
              ("What's a good word for happy?", "Joyful is a good one."),
              ("Tell me something interesting.", "Octopuses have three hearts."),
              ("I watched a good film last night.", "That sounds like a nice evening."),
              ("How many days are in a leap year?", "There are 366 days in a leap year."),
              ("Can you suggest a quick lunch?", "A salad wrap is quick and easy."),
              ("I might go for a walk later.", "A walk sounds refreshing."),
              ("What's the capital of Japan?", "Tokyo is the capital of Japan.")]
ACK = "Got it, thanks for telling me."
SYSTEM = "You are a helpful assistant. Answer briefly."


def make_life(rng, phrasings="train", filler=10):
    """(session 1 messages, session 2 messages before the question, question, answer value, attribute)"""
    s_ids = range(6) if phrasings == "train" else range(6, 8)
    q_ids = range(3) if phrasings == "train" else range(3, 4)
    attrs = list(rng.choice(list(VALUES), size=int(rng.integers(2, 4)), replace=False))
    facts = {a: VALUES[a][int(rng.integers(12))] for a in attrs}
    s1 = []
    talk = [SMALL_TALK[int(i)] for i in rng.choice(len(SMALL_TALK), 2, replace=False)]
    for a in attrs:
        s1 += [{"role": "user", "content": STATE[a][int(rng.choice(list(s_ids)))].format(facts[a])},
               {"role": "assistant", "content": ACK}]
    for u, r in talk:
        s1 += [{"role": "user", "content": u}, {"role": "assistant", "content": r}]
    order = rng.permutation(len(s1) // 2)
    s1 = [m for k in order for m in s1[2 * k:2 * k + 2]]
    s2 = []
    for i in rng.choice(len(SMALL_TALK), filler, replace=True):
        u, r = SMALL_TALK[int(i)]
        s2 += [{"role": "user", "content": u}, {"role": "assistant", "content": r}]
    a = attrs[int(rng.integers(len(attrs)))]
    q = ASK[a][int(rng.choice(list(q_ids)))]
    return s1, s2, q, facts[a], a


# ---------------------------------------------------------------- the memory

class HeldState(nn.Module):
    def __init__(self, d=2048, m=M):
        super().__init__()
        self.s0 = nn.Parameter(torch.randn(m, d) * 0.02)
        self.read = nn.Linear(d, d)
        self.write_emb = nn.Parameter(torch.randn(m, d) * 0.02)
        self.cand = nn.Linear(d, d)
        self.gate = nn.Linear(2 * d, 1)
        nn.init.eye_(self.read.weight)
        nn.init.zeros_(self.read.bias)
        nn.init.zeros_(self.gate.bias)

    def update(self, s, h_write):
        c = self.cand(h_write)
        g = torch.sigmoid(self.gate(torch.cat([h_write, s], -1)))
        return (1 - g) * s + g * c, g


class Door:
    """Puts memory-read embeddings and write embeddings where READ_ID / WRITE_ID sit; keeps the final hidden state."""

    def __init__(self, model):
        lmod = language_model(model)
        self.read = self.write = None
        self.final = None
        self.h1 = lmod.embed_tokens.register_forward_hook(self._embed)
        self.h2 = lmod.embedding_norm.register_forward_hook(self._final)

    def _embed(self, module, args, output):
        ids = args[0]
        r, w = ids == READ_ID, ids == WRITE_ID
        if not (r.any() or w.any()):
            return None
        out = output.clone()
        if r.any() and self.read is not None:
            out[r] = self.read.reshape(-1, out.shape[-1]).to(out.dtype)
        if w.any() and self.write is not None:
            out[w] = self.write.reshape(-1, out.shape[-1]).to(out.dtype)
        return out

    def _final(self, module, args, output):
        self.final = output


def chat_ids(processor, messages, gen=False):
    text = processor.apply_chat_template([{"role": "system", "content": SYSTEM}] + messages, tokenize=False,
                                         add_generation_prompt=gen)
    return processor.tokenizer.encode(text, add_special_tokens=False)


def session2_ids(processor, s2, question, place):
    """Session 2 with M memory-read tokens: at the start, or right before the question."""
    tok = processor.tokenizer
    if place == "start":
        msgs = [{"role": "user", "content": "[[MEM]]"}, {"role": "assistant", "content": "Okay."}] + s2 + \
               [{"role": "user", "content": question}]
    else:
        msgs = s2 + [{"role": "user", "content": "[[MEM]] " + question}]
    text = processor.apply_chat_template([{"role": "system", "content": SYSTEM}] + msgs, tokenize=False,
                                         add_generation_prompt=True)
    a, b = text.split("[[MEM]]", 1)
    return tok.encode(a, add_special_tokens=False) + [READ_ID] * M + tok.encode(b, add_special_tokens=False)


class Memory:
    def __init__(self, lm):
        self.lm = lm
        self.door = Door(lm.model)
        self.mem = HeldState().to(lm.device)

    def write(self, s1_msgs, s):
        """Session 1, then M write tokens: the new state."""
        ids = chat_ids(self.lm.processor, s1_msgs) + [WRITE_ID] * M
        self.door.write = self.mem.write_emb[None]
        x = torch.tensor([ids], device=self.lm.device)
        self.lm.model(input_ids=x, attention_mask=torch.ones_like(x), logits_to_keep=1)
        h = self.door.final[0, -M:].float()
        return self.mem.update(s, h)

    def loss(self, lives, place):
        tok = self.lm.processor.tokenizer
        losses = []
        for s1, s2, q, ans, _ in lives:
            s1_state, _ = self.write(s1, self.mem.s0)
            ids = session2_ids(self.lm.processor, s2, q, place)
            tgt = tok.encode(f"{ans}.<|im_end|>", add_special_tokens=False)
            x = torch.tensor([ids + tgt], device=self.lm.device)
            self.door.read = self.mem.read(s1_state)[None]
            k = len(tgt) + 1
            logits = self.lm.model(input_ids=x, attention_mask=torch.ones_like(x), logits_to_keep=k).logits
            a = len(ids)
            losses.append(F.cross_entropy(logits[0, :len(tgt)].float(), x[0, a:a + len(tgt)]))
        return torch.stack(losses).mean()

    @torch.no_grad()
    def answer(self, life, place, mode="held"):
        lm = self.lm
        s1, s2, q, ans, attr = life
        if mode == "held":
            s1_state, g = self.write(s1, self.mem.s0)
            ids = session2_ids(lm.processor, s2, q, place)
            self.door.read = self.mem.read(s1_state)[None]
        elif mode == "floor":
            ids = chat_ids(lm.processor, s2 + [{"role": "user", "content": q}], gen=True)
        elif mode == "ceiling":
            ids = chat_ids(lm.processor, s1 + s2 + [{"role": "user", "content": q}], gen=True)
        else:                                               # notes, N tokens, written by frozen LFM3 itself
            n = int(mode.split("_")[1])
            nid = chat_ids(lm.processor, s1 + [{"role": "user", "content":
                f"Write brief notes of the facts I told you about myself, in at most {n} words."}], gen=True)
            x = torch.tensor([nid], device=lm.device)
            g = lm.model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=n,
                                  generation_mode="text")
            notes = lm.processor.decode(g.sequences[0, len(nid):int(g.sequence_lengths[0])], skip_special_tokens=True)
            ids = chat_ids(lm.processor, [{"role": "user", "content": f"Notes from our last chat: {notes.strip()}"},
                                          {"role": "assistant", "content": "Okay."}] + s2 +
                           [{"role": "user", "content": q}], gen=True)
        x = torch.tensor([ids], device=lm.device)
        g = lm.model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=16, generation_mode="text")
        reply = lm.processor.decode(g.sequences[0, len(ids):int(g.sequence_lengths[0])], skip_special_tokens=True)
        return reply.strip(), ans.lower() in reply.lower(), len(ids)

    def save(self, path):
        from safetensors.torch import save_file
        save_file({k: v.detach().float().cpu().contiguous() for k, v in self.mem.state_dict().items()}, str(path))

    def load(self, path):
        from safetensors.torch import load_file
        self.mem.load_state_dict(load_file(str(path)))


def evaluate(memory, place, phrasings, n, seed, modes=("held",)):
    rng = np.random.default_rng(seed)
    lives = [make_life(rng, phrasings) for _ in range(n)]
    out, rows = {}, []
    for mode in modes:
        right = 0
        for life in lives:
            reply, ok, ntok = memory.answer(life, place, mode)
            right += ok
            rows.append(dict(mode=mode, attr=life[4], answer=life[3], reply=reply, right=bool(ok), tokens=ntok))
        out[mode] = round(right / n, 4)
    return out, rows


def load_lm(model_dir=None):
    from lfm3_core import Lfm3
    lm = Lfm3(model_dir=model_dir).load()
    lm.model.requires_grad_(False)
    return lm


def train(args):
    lm = load_lm(args.model_dir)
    memory = Memory(lm)
    ckpt = PARTS / f"held_state_{args.place}.safetensors"
    if args.resume and ckpt.exists():
        memory.load(ckpt)
        print(f"Resumed weights from {ckpt}", flush=True)
    opt = torch.optim.AdamW(memory.mem.parameters(), lr=args.lr, weight_decay=0.0)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    log, best = [], (-1.0, None)
    if args.resume and ckpt.exists():
        dev0, _ = evaluate(memory, args.place, "train", 60, seed=10_000)
        best = (dev0["held"], 0)
        print(f"  baseline resumed dev: {dev0}", flush=True)
    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        lives = [make_life(rng, "train") for _ in range(args.batch)]
        loss = memory.loss(lives, args.place)
        warmup = 1.0 if args.resume else min(1.0, step / 100)
        for g in opt.param_groups:
            g["lr"] = args.lr * warmup * (0.1 + 0.9 * (1 - step / args.steps))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(memory.mem.parameters(), 1.0)
        opt.step()
        if step % 50 == 0:
            print(f"step {step} loss {loss.item():.4f} ({time.perf_counter() - t0:.0f} s)", flush=True)
        if step % args.check_every == 0 or step == args.steps:
            dev, _ = evaluate(memory, args.place, "train", 60, seed=10_000 + step)
            log.append(dict(step=step, loss=round(loss.item(), 4), dev_trained_phrasings=dev))
            print(f"  dev (new lives, trained phrasings): {dev}", flush=True)
            if dev["held"] > best[0]:
                best = (dev["held"], step)
                PARTS.mkdir(exist_ok=True)
                memory.save(PARTS / f"held_state_{args.place}.safetensors")
    (LOGS / f"held_state_train_{args.place}.json").write_text(json.dumps(dict(
        date=time.strftime("%Y-%m-%d %H:%M:%S"), place=args.place, steps=args.steps, batch=args.batch, lr=args.lr,
        m=M, best=best, log=log, seconds=round(time.perf_counter() - t0)), indent=2))
    print(f"best dev {best[0]} at step {best[1]}")


def test(args):
    lm = load_lm(args.model_dir)
    memory = Memory(lm)
    memory.load(PARTS / f"held_state_{args.place}.safetensors")
    t0 = time.perf_counter()
    res, rows = evaluate(memory, args.place, args.phrasings, args.n, seed=args.seed,
                         modes=("held", "floor", "ceiling", "notes_16", "notes_32"))
    rep = dict(date=time.strftime("%Y-%m-%d %H:%M:%S"), place=args.place, phrasings=args.phrasings, lives=args.n,
               recall=res, held_over_ceiling=round(res["held"] / max(res["ceiling"], 1e-9), 3),
               pass_mark="T1: held-state recall >= 80% of the ceiling", passed=bool(res["held"] >= 0.8 * res["ceiling"]),
               mean_session2_tokens=round(float(np.mean([r["tokens"] for r in rows if r["mode"] == "held"]))),
               seconds=round(time.perf_counter() - t0), rows=rows)
    (LOGS / f"held_state_test_{args.place}_{args.phrasings}.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["train", "test"])
    ap.add_argument("--place", choices=["start", "question"], default="start")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--check-every", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--phrasings", choices=["train", "heldout"], default="heldout")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--model-dir", default=None, help="Path to local LFM3-Omni-2B directory (or set LFM3_MODEL_DIR)")
    a = ap.parse_args()
    LOGS.mkdir(exist_ok=True)
    sys.exit(train(a) if a.what == "train" else test(a))
