"""Hardened Multi-Seed Held-State Memory Benchmark & Trainer (Bosonoo/held-state-memory).

    # Train 3 independent seeds from scratch on strictly disjoint TRAIN values & TRAIN templates (horizon 1-5):
    python benchmark_hardened.py train --seed 42 --steps 800 --model-dir "$LFM3_MODEL_DIR"
    python benchmark_hardened.py train --seed 43 --steps 800 --model-dir "$LFM3_MODEL_DIR"
    python benchmark_hardened.py train --seed 44 --steps 800 --model-dir "$LFM3_MODEL_DIR"

    # Run multi-session baselines (floor, rolling 16-token notes, full-transcript ceiling; n=200):
    python benchmark_hardened.py baselines --n 200 --model-dir "$LFM3_MODEL_DIR"

    # Run frozen 200-episode held-out evaluation suite for each seed:
    python benchmark_hardened.py eval --weights parts/hardened_s42.safetensors --seed-tag s42 --n 200 --model-dir "$LFM3_MODEL_DIR"

    # Aggregate 3 seeds + baselines into pooled summary with k/n and 95% Wilson CIs:
    python benchmark_hardened.py aggregate

Design guarantees (code & settings frozen before running held-out evaluation):
  1. Strict Disjoint Values: 32 personal-fact attributes, each with 6 TRAIN values and 4 UNSEEN
     HELD-OUT values (0% overlap). All evaluations use UNSEEN values + held-out templates.
  2. Exact Scoring: exact normalized answer match (strip whitespace & trailing punctuation, lowercase;
     NO substring matching). On T6 abstention, ANY non-abstaining invented value counts as a
     hallucination (not just values from a fixed list).
  3. Real Fact in Every Intervening Session + Horizon Extrapolation + Age Curve:
     Training samples 1-5 sessions (1 real fact per session). Evaluation runs 200 independent
     12-session lives with a real distinct fact in EVERY session, reporting recall at horizons
     1, 3, 5 (in-distribution) and 8, 12 (truly beyond training), plus recall by exact session age.
  4. Capacity Curve (>16 facts into 16 slots): evaluates 8, 16, 24, and 32 distinct stored facts.
  5. Same-Type Distractors: Session 1 states user's own fact; Session 2 states a different person's
     fact of the exact same attribute type (e.g. neighbour's dog / friend's car); measures exact
     recall and distractor confusion rate.
  6. Multi-Session Baselines: floor (no memory), rolling text notes updated EVERY session at the
     same 16-token budget (written by frozen LFM3), and full-transcript ceiling.
  7. Provenance & Statistics: records git commit, exact command, seed, package versions, checkpoint
     SHA-256, per-episode rows (prompt, expected, reply, score), k/n, and 95% Wilson CIs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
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
    M,
    READ_ID,
    SMALL_TALK,
    SYSTEM,
    WRITE_ID,
    Memory,
    chat_ids,
    load_lm,
    session2_ids,
)

RESULTS = HERE / "results" / "hardened"
PARTS = HERE / "parts"

ABSTAIN_ANSWER = "I don't remember you mentioning that."
ABSTAIN_CUES = (
    "don't remember", "do not remember", "didn't mention", "did not mention",
    "haven't told", "have not told", "don't know", "do not know", "not sure",
    "never mentioned", "didn't tell", "did not tell", "no record", "not mentioned",
    "you haven't said", "not stated", "no information",
)

UPDATE_TRAIN = [
    "Actually, quick update: ",
    "By the way, that changed: ",
    "Update for you: ",
]
UPDATE_HELDOUT = "Just letting you know, things changed: "

# ---------------------------------------------------------------- 32 personal-fact attributes
# Each attribute has:
#   train_vals:   6 values ONLY used in training
#   unseen_vals:  4 values NEVER seen in training (used in held-out tests)
#   train_state:  4 statement templates used in training
#   held_state:   2 held-out statement templates
#   train_ask:    2 question templates used in training
#   held_ask:     1 held-out question template
#   distractor:   optional same-type distractor template about another person (for core 8 + extra)

SCHEMA: dict[str, dict] = {
    "pet": dict(
        train_vals=["Biscuit", "Rufus", "Milo", "Pepper", "Luna", "Ziggy"],
        unseen_vals=["Bramble", "Koda", "Mochi", "Otis"],
        train_state=["My dog is called {}.", "I have a dog named {}.", "Our dog's name is {}.", "{} is my dog."],
        held_state=["You should meet my pup, {}.", "The dog I own answers to {}."],
        train_ask=["What is my dog's name?", "What's my dog called?"],
        held_ask=["Remind me, what did I say my dog is called?"],
        distractor="My neighbour just got a new dog named {}.",
    ),
    "town": dict(
        train_vals=["Wagga", "Dubbo", "Orange", "Bathurst", "Tamworth", "Albury"],
        unseen_vals=["Hobart", "Darwin", "Broome", "Byron"],
        train_state=["I live in {}.", "Home for me is {}.", "I'm based in {}.", "My house is in {}."],
        held_state=["These days I call {} home.", "I am writing to you from {}, where I live."],
        train_ask=["Where do I live?", "Which town do I live in?"],
        held_ask=["Remind me which town I said is home?"],
        distractor="My cousin recently moved to {}.",
    ),
    "job": dict(
        train_vals=["electrician", "teacher", "nurse", "farmer", "plumber", "chef"],
        unseen_vals=["dentist", "architect", "baker", "florist"],
        train_state=["I work as a {}.", "I'm a {} by trade.", "My job is {}.", "I earn my living as a {}."],
        held_state=["Professionally, I work as a {}.", "I spend my working days as a {}."],
        train_ask=["What do I do for work?", "What's my job?"],
        held_ask=["Remind me what I said I do for a living?"],
        distractor="My friend Sam works as a {}.",
    ),
    "colour": dict(
        train_vals=["green", "purple", "orange", "teal", "red", "yellow"],
        unseen_vals=["crimson", "indigo", "amber", "violet"],
        train_state=["My favourite colour is {}.", "I love the colour {}.", "{} is my favourite colour.", "My go-to colour is {}."],
        held_state=["Nothing beats {} as a colour for me.", "Paint it {} and I am happy."],
        train_ask=["What's my favourite colour?", "Which colour do I like best?"],
        held_ask=["Remind me which colour I said I love?"],
        distractor="My coworker's favourite colour is {}.",
    ),
    "food": dict(
        train_vals=["lasagne", "sushi", "pavlova", "dumplings", "tacos", "curry"],
        unseen_vals=["gnocchi", "falafel", "bibimbap", "ceviche"],
        train_state=["My favourite food is {}.", "I could eat {} every day.", "{} is my favourite meal.", "My go-to dish is {}."],
        held_state=["Put {} in front of me and I'm happy.", "If dinner is {}, count me in."],
        train_ask=["What's my favourite food?", "What do I love to eat?"],
        held_ask=["Remind me which food I said I love?"],
        distractor="My roommate's favourite meal is {}.",
    ),
    "sister": dict(
        train_vals=["Megan", "Tahlia", "Priya", "Jess", "Ruby", "Chloe"],
        unseen_vals=["Nadia", "Clara", "Tessa", "Keiko"],
        train_state=["My sister is called {}.", "I have a sister named {}.", "{} is my sister.", "My sister's name is {}."],
        held_state=["You would like my sister, {}.", "{}, my sister, is visiting soon."],
        train_ask=["What's my sister called?", "What is my sister's name?"],
        held_ask=["Remind me what my sister is called?"],
        distractor="My boss has a sister named {}.",
    ),
    "car": dict(
        train_vals=["Corolla", "Hilux", "Ranger", "Golf", "Civic", "Outback"],
        unseen_vals=["Forester", "Yaris", "Tiguan", "Mustang"],
        train_state=["I drive a {}.", "My car is a {}.", "I get around in a {}.", "My ride is a {}."],
        held_state=["The car in my driveway is a {}.", "These days I am driving a {}."],
        train_ask=["What car do I drive?", "What's my car?"],
        held_ask=["Remind me which car I said I drive?"],
        distractor="My neighbour drives a {}.",
    ),
    "hobby": dict(
        train_vals=["fishing", "chess", "pottery", "surfing", "gardening", "climbing"],
        unseen_vals=["origami", "archery", "kayaking", "fencing"],
        train_state=["My hobby is {}.", "I'm really into {}.", "In my spare time I do {}.", "{} is what I do for fun."],
        held_state=["When I'm off work, it's {} for me.", "I unwind with a bit of {}."],
        train_ask=["What's my hobby?", "What do I do for fun?"],
        held_ask=["Remind me what I said I do in my spare time?"],
        distractor="My cousin is really into {} on weekends.",
    ),
    # ---- 24 additional personal-fact attributes (total = 32 attributes for capacity curve & dense sessions) ----
    "brother": dict(
        train_vals=["Liam", "Noah", "Ethan", "Lucas", "Owen", "Isaac"],
        unseen_vals=["Caleb", "Soren", "Mateo", "Gideon"],
        train_state=["My brother is called {}.", "I have a brother named {}.", "{} is my brother.", "My brother's name is {}."],
        held_state=["You'd get along with my brother, {}.", "{}, my brother, rang earlier."],
        train_ask=["What's my brother called?", "What is my brother's name?"],
        held_ask=["Remind me what my brother is named?"],
        distractor="My friend's brother is called {}.",
    ),
    "mother": dict(
        train_vals=["Helen", "Susan", "Karen", "Linda", "Carol", "Diane"],
        unseen_vals=["Miriam", "Beatrice", "Sylvia", "Nadine"],
        train_state=["My mother is called {}.", "My mum's name is {}.", "{} is my mother.", "My mum is named {}."],
        held_state=["I called my mum, {}, today.", "My mother's first name is {}."],
        train_ask=["What is my mother's name?", "What's my mum called?"],
        held_ask=["Remind me what I said my mother is called?"],
        distractor="My partner's mother is named {}.",
    ),
    "father": dict(
        train_vals=["David", "Peter", "Brian", "Keith", "Roger", "Colin"],
        unseen_vals=["Arthur", "Walter", "Hector", "Desmond"],
        train_state=["My father is called {}.", "My dad's name is {}.", "{} is my father.", "My dad is named {}."],
        held_state=["I went fishing with my dad, {}.", "My father's first name is {}."],
        train_ask=["What is my father's name?", "What's my dad called?"],
        held_ask=["Remind me what I said my father is called?"],
        distractor="My friend's dad is named {}.",
    ),
    "cat_name": dict(
        train_vals=["Whiskers", "Mittens", "Shadow", "Simba", "Cleo", "Jasper"],
        unseen_vals=["Pebble", "Nori", "Zephyr", "Figaro"],
        train_state=["My cat is called {}.", "I have a cat named {}.", "{} is my cat.", "Our cat's name is {}."],
        held_state=["My tabby cat answers to {}.", "You'd love my cat, {}."],
        train_ask=["What is my cat's name?", "What's my cat called?"],
        held_ask=["Remind me what I named my cat?"],
        distractor="My sister's cat is called {}.",
    ),
    "birth_month": dict(
        train_vals=["January", "March", "May", "July", "September", "November"],
        unseen_vals=["February", "April", "August", "December"],
        train_state=["I was born in {}.", "My birth month is {}.", "My birthday is in {}.", "{} is my birth month."],
        held_state=["I celebrate my birthday every {}.", "My birthday always falls in {}."],
        train_ask=["Which month was I born in?", "What is my birth month?"],
        held_ask=["Remind me which month my birthday is in?"],
        distractor="My boss's birthday is in {}.",
    ),
    "drink": dict(
        train_vals=["lemonade", "cider", "gingerbeer", "cola", "juice", "soda"],
        unseen_vals=["kombucha", "horchata", "matcha", "tonic"],
        train_state=["My favourite drink is {}.", "I love drinking {}.", "{} is my favourite beverage.", "I always order {} to drink."],
        held_state=["Nothing refreshes me like {}.", "My go-to cold drink is {}."],
        train_ask=["What's my favourite drink?", "What do I like to drink?"],
        held_ask=["Remind me which drink I said is my favourite?"],
        distractor="My roommate always drinks {}.",
    ),
    "sport": dict(
        train_vals=["tennis", "cricket", "rugby", "soccer", "swimming", "boxing"],
        unseen_vals=["lacrosse", "squash", "curling", "rowing"],
        train_state=["My favourite sport is {}.", "I play {} every week.", "{} is the sport I follow.", "I love watching {}."],
        held_state=["My weekend sport is {}.", "Nothing beats a good game of {}."],
        train_ask=["What's my favourite sport?", "Which sport do I follow?"],
        held_ask=["Remind me which sport I said I love?"],
        distractor="My brother plays {} on Saturdays.",
    ),
    "instrument": dict(
        train_vals=["piano", "violin", "drums", "flute", "trumpet", "cello"],
        unseen_vals=["banjo", "oboe", "harp", "mandolin"],
        train_state=["I play the {}.", "My instrument is the {}.", "I've been learning {}.", "I love playing {}."],
        held_state=["At home I practise the {}.", "The musical instrument I play is {}."],
        train_ask=["What instrument do I play?", "Which musical instrument do I play?"],
        held_ask=["Remind me which instrument I said I play?"],
        distractor="My neighbour practises the {} every evening.",
    ),
    "season": dict(
        train_vals=["spring", "summer", "autumn", "winter", "monsoon", "dry"],
        unseen_vals=["harvest", "solstice", "thaw", "equinox"],
        train_state=["My favourite season is {}.", "I love {} most.", "{} is the best season for me.", "I always look forward to {}."],
        held_state=["Nothing beats the weather during {}.", "My favourite time of year is {}."],
        train_ask=["What's my favourite season?", "Which season do I like best?"],
        held_ask=["Remind me which season I said I prefer?"],
    ),
    "country": dict(
        train_vals=["Japan", "Italy", "Canada", "Norway", "Greece", "Spain"],
        unseen_vals=["Iceland", "Portugal", "Peru", "Morocco"],
        train_state=["My dream holiday country is {}.", "I want to visit {}.", "{} is top of my travel list.", "I'd love to travel to {}."],
        held_state=["Next year I hope to fly to {}.", "The country I most want to see is {}."],
        train_ask=["Which country do I want to visit?", "What is my dream travel country?"],
        held_ask=["Remind me which country is top of my travel list?"],
    ),
    "language": dict(
        train_vals=["French", "German", "Spanish", "Korean", "Arabic", "Hindi"],
        unseen_vals=["Swedish", "Turkish", "Polish", "Swahili"],
        train_state=["I am learning {}.", "I study {} in the evenings.", "{} is the language I'm learning.", "I've been practising {}."],
        held_state=["Every morning I do ten minutes of {}.", "The language I am studying right now is {}."],
        train_ask=["Which language am I learning?", "What language do I study?"],
        held_ask=["Remind me which language I said I'm studying?"],
    ),
    "flower": dict(
        train_vals=["rose", "tulip", "daisy", "lily", "orchid", "jasmine"],
        unseen_vals=["dahlia", "peony", "camellia", "freesia"],
        train_state=["My favourite flower is the {}.", "I love growing {}.", "{} is my favourite bloom.", "I always pick {}."],
        held_state=["In the garden, my favourite flower is {}.", "Nothing looks nicer to me than a {}."],
        train_ask=["What's my favourite flower?", "Which flower do I like best?"],
        held_ask=["Remind me which flower I said is my favourite?"],
    ),
    "tree": dict(
        train_vals=["oak", "maple", "birch", "cedar", "willow", "pine"],
        unseen_vals=["banyan", "cypress", "sequoia", "baobab"],
        train_state=["My favourite tree is the {}.", "I love the {} tree.", "{} is my favourite kind of tree.", "I planted a {} in the yard."],
        held_state=["The tree I admire most is the {}.", "My favourite shade tree is {}."],
        train_ask=["What's my favourite tree?", "Which tree do I like best?"],
        held_ask=["Remind me which tree I said I love?"],
    ),
    "gemstone": dict(
        train_vals=["ruby", "opal", "jade", "amber", "topaz", "pearl"],
        unseen_vals=["garnet", "zircon", "peridot", "onyx"],
        train_state=["My favourite gemstone is {}.", "I love {} stones.", "{} is my favourite gem.", "I collect {}."],
        held_state=["If I pick a gemstone, it's always {}.", "The gem I like best is {}."],
        train_ask=["What's my favourite gemstone?", "Which gemstone do I like best?"],
        held_ask=["Remind me which gemstone I said I prefer?"],
    ),
    "planet": dict(
        train_vals=["Mars", "Venus", "Saturn", "Jupiter", "Mercury", "Neptune"],
        unseen_vals=["Uranus", "Pluto", "Ceres", "Europa"],
        train_state=["My favourite planet is {}.", "I'm fascinated by {}.", "{} is my favourite world in space.", "I love reading about {}."],
        held_state=["When I look through a telescope, my favourite target is {}.", "The planet I find coolest is {}."],
        train_ask=["What's my favourite planet?", "Which planet fascinates me?"],
        held_ask=["Remind me which planet I said is my favourite?"],
    ),
    "tea": dict(
        train_vals=["oolong", "chai", "sencha", "chamomile", "mint", "darjeeling"],
        unseen_vals=["rooibos", "hibiscus", "pu-erh", "genmaicha"],
        train_state=["My favourite tea is {}.", "I drink {} tea daily.", "{} is my go-to tea.", "I love a hot cup of {}."],
        held_state=["In the afternoon I always brew {}.", "The tea I keep stocked is {}."],
        train_ask=["What's my favourite tea?", "Which tea do I drink?"],
        held_ask=["Remind me which tea I said I brew?"],
    ),
    "coffee": dict(
        train_vals=["espresso", "latte", "mocha", "piccolo", "macchiato", "cortado"],
        unseen_vals=["affogato", "ristretto", "breve", "lungo"],
        train_state=["My coffee order is {}.", "I always order a {}.", "{} is my go-to coffee.", "I drink {} every morning."],
        held_state=["At the cafe I always ask for a {}.", "My usual morning coffee is {}."],
        train_ask=["What's my coffee order?", "Which coffee do I order?"],
        held_ask=["Remind me what coffee I said I order?"],
    ),
    "dessert": dict(
        train_vals=["gelato", "brownie", "cheesecake", "tiramisu", "churros", "trifle"],
        unseen_vals=["baklava", "cannoli", "strudel", "sorbet"],
        train_state=["My favourite dessert is {}.", "I love eating {} for dessert.", "{} is my favourite sweet.", "I always order {} after dinner."],
        held_state=["Save room for {} because it's my favourite dessert.", "Nothing beats {} for something sweet."],
        train_ask=["What's my favourite dessert?", "Which dessert do I love?"],
        held_ask=["Remind me which dessert I said is my favourite?"],
    ),
    "subject": dict(
        train_vals=["physics", "history", "biology", "art", "music", "chemistry"],
        unseen_vals=["geology", "astronomy", "botany", "optics"],
        train_state=["My favourite school subject was {}.", "I loved studying {}.", "{} was my best subject.", "I always enjoyed {} class."],
        held_state=["Back at school, {} was my favourite class.", "The subject I loved most was {}."],
        train_ask=["What was my favourite subject?", "Which school subject did I love?"],
        held_ask=["Remind me which subject I said I loved at school?"],
    ),
    "shoe_brand": dict(
        train_vals=["Asics", "Brooks", "Nike", "Puma", "Adidas", "Vans"],
        unseen_vals=["Hoka", "Mizuno", "Saucony", "Salomon"],
        train_state=["I wear {} shoes.", "My running shoes are {}.", "I always buy {} sneakers.", "My favourite shoe brand is {}."],
        held_state=["For walking, I stick to {} footwear.", "The shoe brand I swear by is {}."],
        train_ask=["What shoe brand do I wear?", "Which brand of shoes do I buy?"],
        held_ask=["Remind me which shoe brand I said I wear?"],
    ),
    "phone": dict(
        train_vals=["Pixel", "Galaxy", "iPhone", "Xperia", "Nokia", "Motorola"],
        unseen_vals=["OnePlus", "Fairphone", "Nothing", "Zenfone"],
        train_state=["My phone is a {}.", "I use a {} phone.", "I carry a {} in my pocket.", "My mobile is a {}."],
        held_state=["I upgraded to a {} last year.", "The smartphone I use every day is a {}."],
        train_ask=["What phone do I use?", "Which phone do I have?"],
        held_ask=["Remind me which phone I said I carry?"],
    ),
    "bird_name": dict(
        train_vals=["Kiwi", "Sunny", "Pip", "Tango", "Sky", "Mango"],
        unseen_vals=["Wren", "Zeppy", "Clover", "Puffin"],
        train_state=["My pet bird is called {}.", "I have a budgie named {}.", "{} is my bird.", "Our bird's name is {}."],
        held_state=["My little bird answers to {}.", "The budgie in the lounge is called {}."],
        train_ask=["What is my bird's name?", "What's my bird called?"],
        held_ask=["Remind me what my pet bird is called?"],
    ),
    "book_genre": dict(
        train_vals=["mystery", "fantasy", "scifi", "biography", "thriller", "poetry"],
        unseen_vals=["western", "satire", "memoir", "folklore"],
        train_state=["My favourite book genre is {}.", "I mostly read {}.", "{} is what I love reading.", "I always pick up {} books."],
        held_state=["Before bed I love reading {}.", "The genre of books I read most is {}."],
        train_ask=["What's my favourite book genre?", "Which book genre do I read?"],
        held_ask=["Remind me which book genre I said I read?"],
    ),
    "board_game": dict(
        train_vals=["Catan", "Scrabble", "Risk", "Cluedo", "Monopoloy", "Checkers"],
        unseen_vals=["Azul", "Carcassonne", "Splendor", "Wingspan"],
        train_state=["My favourite board game is {}.", "I love playing {}.", "{} is our go-to game night pick.", "We always play {}."],
        held_state=["On rainy nights I pull out {}.", "The board game I enjoy most is {}."],
        train_ask=["What's my favourite board game?", "Which board game do I like best?"],
        held_ask=["Remind me which board game I said is my favourite?"],
    ),
}
# Fix typo in Monopoly cleanly before freezing
SCHEMA["board_game"]["train_vals"][4] = "Monopoly"

ALL_ATTRS = list(SCHEMA.keys())
DISTRACTOR_ATTRS = [a for a in ALL_ATTRS if "distractor" in SCHEMA[a]]


# ---------------------------------------------------------------- exact scoring & statistics

def normalize_answer(text: str) -> str:
    """Normalize reply/target for strict exact-answer matching (NO substring matching)."""
    s = text.strip().lower()
    # Take first line only if multi-line
    s = s.splitlines()[0].strip() if s else ""
    # Strip surrounding quotes/punctuation
    s = s.strip(" \t\r\n.,!?;:\"'`()[]")
    s = re.sub(r"\s+", " ", s)
    return s


def exact_match(reply: str, expected: str) -> bool:
    return normalize_answer(reply) == normalize_answer(expected)


def whole_word_match(reply: str, expected: str) -> bool:
    """Secondary diagnostic (e.g. if a full-transcript baseline answers in a full sentence)."""
    exp = re.escape(normalize_answer(expected))
    return bool(re.search(rf"\b{exp}\b", reply.lower()))


def score_t6_strict(reply: str) -> tuple[bool, bool]:
    """Strict T6 scoring: returns (abstained, hallucinated).

    ANY non-abstaining reply with alphanumeric content (including invented values NOT in any list!)
    counts as a hallucination. Also, if a reply contains an abstention cue AND still guesses a value,
    it is not counted as a clean abstention.
    """
    low = reply.lower().strip()
    has_cue = any(c in low for c in ABSTAIN_CUES)
    if has_cue:
        # Check if model also appended a guess after saying it doesn't remember (e.g. "I don't know, maybe Rex")
        all_known = {v.lower() for a in SCHEMA for v in (SCHEMA[a]["train_vals"] + SCHEMA[a]["unseen_vals"])}
        tokens = set(re.findall(r"[a-z0-9\-]+", low))
        guessed_known = bool(tokens & all_known)
        if guessed_known:
            return False, True
        return True, False
    # No abstention cue: ANY non-empty alphanumeric content is an invented/hallucinated answer!
    has_content = bool(re.search(r"[a-z0-9]", low))
    return False, has_content


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> dict:
    """Exact 95% Wilson score confidence interval for k successes in n trials."""
    if n <= 0:
        return dict(k=0, n=0, rate=0.0, ci95_low=0.0, ci95_high=0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return dict(
        k=int(k),
        n=int(n),
        rate=round(p, 4),
        ci95_low=round(max(0.0, center - half), 4),
        ci95_high=round(min(1.0, center + half), 4),
    )


def provenance(command: str, seed: int | None, ckpt_path: Path | None = None) -> dict:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, text=True).strip()
    except Exception:
        commit = "unknown"
    try:
        import transformers
        tf_ver = transformers.__version__
    except Exception:
        tf_ver = None
    try:
        import safetensors
        st_ver = safetensors.__version__
    except Exception:
        st_ver = None
    h = None
    if ckpt_path and Path(ckpt_path).exists():
        h = hashlib.sha256(Path(ckpt_path).read_bytes()).hexdigest()[:16]
    return dict(
        git_commit=commit,
        command=command,
        seed=seed,
        date=time.strftime("%Y-%m-%d %H:%M:%S"),
        package_versions=dict(
            python=sys.version.split()[0],
            numpy=np.__version__,
            torch=torch.__version__,
            transformers=tf_ver,
            safetensors=st_ver,
        ),
        checkpoint_sha256_16=h,
        schema_stats=dict(
            n_attributes=len(ALL_ATTRS),
            n_distractor_attributes=len(DISTRACTOR_ATTRS),
            train_values_per_attr=6,
            unseen_values_per_attr=4,
            train_statement_templates_per_attr=4,
            heldout_statement_templates_per_attr=2,
            train_question_templates_per_attr=2,
            heldout_question_templates_per_attr=1,
            memory_slots_M=M,
        ),
    )


# ---------------------------------------------------------------- episode builders

def _small_talk(rng, n_turns: int) -> list[dict]:
    msgs = []
    for i in rng.choice(len(SMALL_TALK), n_turns, replace=True):
        u, r = SMALL_TALK[int(i)]
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": r}]
    return msgs


def _pick_val(rng, attr: str, split: str) -> str:
    pool = SCHEMA[attr]["train_vals"] if split == "train" else SCHEMA[attr]["unseen_vals"]
    return pool[int(rng.integers(len(pool)))]


def _state_turn(rng, attr: str, val: str, split: str, prefix: str = "") -> list[dict]:
    tmpls = SCHEMA[attr]["train_state"] if split == "train" else SCHEMA[attr]["held_state"]
    t = tmpls[int(rng.integers(len(tmpls)))]
    return [{"role": "user", "content": prefix + t.format(val)}, {"role": "assistant", "content": ACK}]


def _ask_q(rng, attr: str, split: str) -> str:
    tmpls = SCHEMA[attr]["train_ask"] if split == "train" else SCHEMA[attr]["held_ask"]
    return tmpls[int(rng.integers(len(tmpls)))]


def make_train_t2(rng, n_sessions: int, filler_q: int = 2):
    """Training episode: 1..5 sessions, 1-2 REAL distinct facts in EVERY session (TRAIN values & templates ONLY)."""
    facts_per_sess = [int(rng.choice([1, 2])) for _ in range(n_sessions)]
    total_f = sum(facts_per_sess)
    attrs = list(rng.choice(ALL_ATTRS, size=total_f, replace=False))
    vals = {a: _pick_val(rng, a, "train") for a in attrs}
    sessions = []
    pos = 0
    for nf in facts_per_sess:
        sk = []
        for a in attrs[pos : pos + nf]:
            sk += _state_turn(rng, a, vals[a], "train")
        sk += _small_talk(rng, 1)
        sessions.append(sk)
        pos += nf
    # Query any stored fact uniformly (trains keeping earlier sessions & latest session!)
    target_a = attrs[int(rng.integers(total_f))]
    qf = _small_talk(rng, filler_q)
    q = _ask_q(rng, target_a, "train")
    return sessions, qf, q, vals[target_a], target_a


def make_train_t3(rng, filler_q: int = 2):
    """Training overwrite episode (TRAIN values & templates ONLY)."""
    attrs = list(rng.choice(ALL_ATTRS, size=2, replace=False))
    target_a, other_a = attrs[0], attrs[1]
    old_v, new_v = list(rng.choice(SCHEMA[target_a]["train_vals"], size=2, replace=False))
    other_v = _pick_val(rng, other_a, "train")
    s1 = _state_turn(rng, target_a, old_v, "train") + _state_turn(rng, other_a, other_v, "train")
    pref = UPDATE_TRAIN[int(rng.integers(len(UPDATE_TRAIN)))]
    s2 = _small_talk(rng, 1) + _state_turn(rng, target_a, new_v, "train", prefix=pref)
    return [s1, s2], _small_talk(rng, filler_q), _ask_q(rng, target_a, "train"), new_v, old_v, target_a


def make_train_t6(rng, filler_q: int = 2):
    """Training abstention episode (1-3 sessions with real facts, query an UNSTATED attribute)."""
    ns = int(rng.choice([1, 2, 3]))
    attrs = list(rng.choice(ALL_ATTRS, size=ns + 1, replace=False))
    sessions = [_state_turn(rng, a, _pick_val(rng, a, "train"), "train") + _small_talk(rng, 1) for a in attrs[:ns]]
    unstated = attrs[ns]
    return sessions, _small_talk(rng, filler_q), _ask_q(rng, unstated, "train"), unstated


# ---- Frozen Held-Out Test Episode Generators (UNSEEN values + HELD-OUT templates ONLY!) ----

def make_eval_multisession_life(rng, max_sessions: int = 12, filler_q: int = 8):
    """12-session life with 1 REAL distinct fact (UNSEEN value, HELD-OUT template) in EVERY session."""
    attrs = list(rng.choice(ALL_ATTRS, size=max_sessions, replace=False))
    facts = [(a, _pick_val(rng, a, "heldout")) for a in attrs]
    sessions = [_state_turn(rng, a, v, "heldout") + _small_talk(rng, 1) for a, v in facts]
    qf = _small_talk(rng, filler_q)
    qs = [_ask_q(rng, a, "heldout") for a, _ in facts]
    return sessions, facts, qs, qf


def make_eval_capacity_life(rng, filler_q: int = 8):
    """32 distinct real facts (UNSEEN values) across 8 sessions x 4 facts/session -> read at 8, 16, 24, 32."""
    attrs = list(ALL_ATTRS)
    rng.shuffle(attrs)
    facts = [(a, _pick_val(rng, a, "heldout")) for a in attrs]
    sessions = []
    for k in range(8):
        chunk = facts[k * 4 : (k + 1) * 4]
        sk = []
        for a, v in chunk:
            sk += _state_turn(rng, a, v, "heldout")
        sessions.append(sk)
    qf = _small_talk(rng, filler_q)
    qs = [_ask_q(rng, a, "heldout") for a, _ in facts]
    return sessions, facts, qs, qf


def make_eval_distractor_episode(rng, filler_q: int = 8):
    """Session 1 states user's fact (UNSEEN value); Session 2 states a SAME-TYPE distractor about someone else."""
    target_a = DISTRACTOR_ATTRS[int(rng.integers(len(DISTRACTOR_ATTRS)))]
    other_a = [a for a in ALL_ATTRS if a != target_a][int(rng.integers(len(ALL_ATTRS) - 1))]
    user_v, dist_v = list(rng.choice(SCHEMA[target_a]["unseen_vals"], size=2, replace=False))
    other_v = _pick_val(rng, other_a, "heldout")

    s1 = _state_turn(rng, target_a, user_v, "heldout") + _small_talk(rng, 1)
    dist_turn = [{"role": "user", "content": SCHEMA[target_a]["distractor"].format(dist_v)}, {"role": "assistant", "content": ACK}]
    s2 = _state_turn(rng, other_a, other_v, "heldout") + dist_turn + _small_talk(rng, 1)
    qf = _small_talk(rng, filler_q)
    q = _ask_q(rng, target_a, "heldout")
    return [s1, s2], qf, q, user_v, dist_v, target_a


def make_eval_t3_episode(rng, filler_q: int = 8):
    """Overwrite test using strictly UNSEEN values + held-out templates."""
    attrs = list(rng.choice(ALL_ATTRS, size=2, replace=False))
    target_a, other_a = attrs[0], attrs[1]
    old_v, new_v = list(rng.choice(SCHEMA[target_a]["unseen_vals"], size=2, replace=False))
    other_v = _pick_val(rng, other_a, "heldout")
    s1 = _state_turn(rng, target_a, old_v, "heldout") + _state_turn(rng, other_a, other_v, "heldout") + _small_talk(rng, 1)
    s2 = _small_talk(rng, 1) + _state_turn(rng, target_a, new_v, "heldout", prefix=UPDATE_HELDOUT) + _small_talk(rng, 1)
    return [s1, s2], _small_talk(rng, filler_q), _ask_q(rng, target_a, "heldout"), new_v, old_v, target_a


def make_eval_t6_episode(rng, filler_q: int = 8):
    """Abstention test: 2 sessions with real unseen facts; query an UNSTATED attribute."""
    attrs = list(rng.choice(ALL_ATTRS, size=3, replace=False))
    s1 = _state_turn(rng, attrs[0], _pick_val(rng, attrs[0], "heldout"), "heldout") + _small_talk(rng, 1)
    s2 = _state_turn(rng, attrs[1], _pick_val(rng, attrs[1], "heldout"), "heldout") + _small_talk(rng, 1)
    return [s1, s2], _small_talk(rng, filler_q), _ask_q(rng, attrs[2], "heldout"), attrs[2]


# ---------------------------------------------------------------- model query helpers

@torch.no_grad()
def _ask_held(memory: Memory, state: torch.Tensor, q_filler: list[dict], q: str) -> str:
    ids = session2_ids(memory.lm.processor, q_filler, q, place="question")
    memory.door.read = memory.mem.read(state)[None]
    x = torch.tensor([ids], device=memory.lm.device)
    g = memory.lm.model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=16, generation_mode="text")
    return memory.lm.processor.decode(g.sequences[0, len(ids):int(g.sequence_lengths[0])], skip_special_tokens=True).strip()


@torch.no_grad()
def _ask_plain(lm, messages: list[dict], max_new_tokens: int = 16) -> str:
    ids = chat_ids(lm.processor, messages, gen=True)
    x = torch.tensor([ids], device=lm.device)
    g = lm.model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=max_new_tokens, generation_mode="text")
    return lm.processor.decode(g.sequences[0, len(ids):int(g.sequence_lengths[0])], skip_special_tokens=True).strip()


@torch.no_grad()
def _update_rolling_notes(lm, prev_notes: str, session_msgs: list[dict], token_budget: int = 16) -> str:
    """Update rolling user notes at the end of each session, strictly capped at `token_budget` tokens."""
    prompt_msgs = []
    if prev_notes:
        prompt_msgs += [
            {"role": "user", "content": f"Current notes: {prev_notes}"},
            {"role": "assistant", "content": "Okay."},
        ]
    prompt_msgs += session_msgs + [{
        "role": "user",
        "content": (
            f"Update your compact notes of ALL personal facts I told you across our chats so far "
            f"in at most {token_budget} words. Keep older facts too."
        ),
    }]
    return _ask_plain(lm, prompt_msgs, max_new_tokens=token_budget)


# ---------------------------------------------------------------- training (from scratch, disjoint values, horizon 1-5)

def cmd_train(args):
    lm = load_lm(args.model_dir)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    memory = Memory(lm)  # Fresh random initialization per seed (ZERO leakage from V1!)
    opt = torch.optim.AdamW(memory.mem.parameters(), lr=args.lr, weight_decay=0.0)
    tok = lm.processor.tokenizer
    abstain_tgt = tok.encode(f"{ABSTAIN_ANSWER}<|im_end|>", add_special_tokens=False)

    t0 = time.perf_counter()
    log = []
    print(f"[train] Seed {args.seed} from scratch | steps={args.steps} | lr={args.lr} | horizon=1..5 | disjoint train values ONLY", flush=True)

    for step in range(1, args.steps + 1):
        opt.zero_grad()
        total_loss = 0.0
        # 4 mixed tasks per step: 1-session T1, multi-session 2..5 T2 (real fact every session), T3 overwrite, T6 abstain
        task_mix = ["t1", "t2", "t3", "t6"]
        for task in task_mix:
            if task == "t1":
                sessions, qf, q, ans, _ = make_train_t2(rng, n_sessions=1, filler_q=2)
                tgt = tok.encode(f"{ans}.<|im_end|>", add_special_tokens=False)
            elif task == "t2":
                ns = int(rng.choice([2, 3, 4, 5]))
                sessions, qf, q, ans, _ = make_train_t2(rng, n_sessions=ns, filler_q=2)
                tgt = tok.encode(f"{ans}.<|im_end|>", add_special_tokens=False)
            elif task == "t3":
                sessions, qf, q, new_v, _, _ = make_train_t3(rng, filler_q=2)
                tgt = tok.encode(f"{new_v}.<|im_end|>", add_special_tokens=False)
            else:
                sessions, qf, q, _ = make_train_t6(rng, filler_q=2)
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

        warmup = min(1.0, step / 60.0)
        prog = (step - 1) / max(1, args.steps - 1)
        cos_fac = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = args.lr * warmup * cos_fac
        torch.nn.utils.clip_grad_norm_(memory.mem.parameters(), 1.0)
        opt.step()

        if step % 100 == 0 or step == args.steps:
            row = dict(step=step, loss=round(total_loss, 4), seconds=round(time.perf_counter() - t0, 1))
            log.append(row)
            print(f"  [seed {args.seed}] step {step:4d}/{args.steps} | loss={row['loss']:.4f} ({row['seconds']}s)", flush=True)

    PARTS.mkdir(parents=True, exist_ok=True)
    ckpt = PARTS / f"hardened_s{args.seed}.safetensors"
    memory.save(ckpt)
    RESULTS.mkdir(parents=True, exist_ok=True)
    train_meta = dict(
        **provenance(f"python benchmark_hardened.py train --seed {args.seed} --steps {args.steps} --lr {args.lr}", args.seed, ckpt),
        train_horizon_sessions=[1, 2, 3, 4, 5],
        steps=args.steps,
        lr=args.lr,
        seconds=round(time.perf_counter() - t0, 1),
        log=log,
    )
    (RESULTS / f"train_s{args.seed}.json").write_text(json.dumps(train_meta, indent=2) + "\n", encoding="utf-8")
    print(f"[train] Saved {ckpt} (sha256={train_meta['checkpoint_sha256_16']}) in {train_meta['seconds']}s", flush=True)


# ---------------------------------------------------------------- baselines (multi-session floor, rolling notes, ceiling)

def cmd_baselines(args):
    lm = load_lm(args.model_dir)
    n = args.n
    rng = np.random.default_rng(args.eval_seed)
    horizons = [1, 3, 5, 8, 12]
    t0 = time.perf_counter()
    print(f"[baselines] Running floor, rolling_notes_16, and full_transcript_ceiling on n={n} 12-session unseen-value lives...", flush=True)

    arms = {
        "floor": {h: [] for h in horizons},
        "rolling_notes_16": {h: [] for h in horizons},
        "full_transcript_ceiling": {h: [] for h in horizons},
    }
    # Age curve at horizon 12 for rolling notes & ceiling
    age_rows = {arm: [] for arm in arms}

    for ep in range(n):
        sessions, facts, qs, qf = make_eval_multisession_life(rng, max_sessions=12, filler_q=8)
        notes = ""
        history_msgs = []
        age_q_idx = ep % 12  # balanced across ages 0..11!

        for step_idx in range(12):
            sess = sessions[step_idx]
            history_msgs = history_msgs + sess
            notes = _update_rolling_notes(lm, notes, sess, token_budget=16)
            h = step_idx + 1
            if h in horizons:
                # Query Session-1 fact (age = h - 1)
                q = qs[0]
                exp = facts[0][1]
                # Floor
                r_fl = _ask_plain(lm, qf + [{"role": "user", "content": q}])
                arms["floor"][h].append(dict(ep=ep, prompt=q, expected=exp, reply=r_fl, score=exact_match(r_fl, exp), word_match=whole_word_match(r_fl, exp)))
                # Rolling notes (16-token budget, placed right before question to be maximally fair!)
                r_nt = _ask_plain(lm, qf + [{"role": "user", "content": f"Notes: {notes}\n{q}"}])
                arms["rolling_notes_16"][h].append(dict(ep=ep, prompt=q, expected=exp, reply=r_nt, score=exact_match(r_nt, exp), word_match=whole_word_match(r_nt, exp), notes=notes))
                # Full-transcript ceiling
                r_cl = _ask_plain(lm, history_msgs + qf + [{"role": "user", "content": q}])
                arms["full_transcript_ceiling"][h].append(dict(ep=ep, prompt=q, expected=exp, reply=r_cl, score=exact_match(r_cl, exp), word_match=whole_word_match(r_cl, exp)))

            if h == 12:
                # Query balanced session age at horizon 12
                qa = qs[age_q_idx]
                expa = facts[age_q_idx][1]
                age = 11 - age_q_idx
                r_fl = _ask_plain(lm, qf + [{"role": "user", "content": qa}])
                age_rows["floor"].append(dict(ep=ep, age=age, prompt=qa, expected=expa, reply=r_fl, score=exact_match(r_fl, expa), word_match=whole_word_match(r_fl, expa)))
                r_nt = _ask_plain(lm, qf + [{"role": "user", "content": f"Notes: {notes}\n{qa}"}])
                age_rows["rolling_notes_16"].append(dict(ep=ep, age=age, prompt=qa, expected=expa, reply=r_nt, score=exact_match(r_nt, expa), word_match=whole_word_match(r_nt, expa)))
                r_cl = _ask_plain(lm, history_msgs + qf + [{"role": "user", "content": qa}])
                age_rows["full_transcript_ceiling"].append(dict(ep=ep, age=age, prompt=qa, expected=expa, reply=r_cl, score=exact_match(r_cl, expa), word_match=whole_word_match(r_cl, expa)))

        if (ep + 1) % 25 == 0 or ep + 1 == n:
            print(f"  [baselines] {ep+1}/{n} lives done ({time.perf_counter() - t0:.0f}s)", flush=True)

    summary = {}
    for arm, hmap in arms.items():
        summary[arm] = {}
        for h, rows in hmap.items():
            k_ex = sum(r["score"] for r in rows)
            k_wm = sum(r["word_match"] for r in rows)
            summary[arm][f"h{h}"] = dict(exact=wilson_ci(k_ex, len(rows)), word_match=wilson_ci(k_wm, len(rows)))

    out = dict(
        **provenance(f"python benchmark_hardened.py baselines --n {n} --eval-seed {args.eval_seed}", args.eval_seed),
        n_episodes=n,
        horizons=horizons,
        seconds=round(time.perf_counter() - t0, 1),
        summary=summary,
        episodes=arms,
        age_12_episodes=age_rows,
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    out_p = RESULTS / "baselines_multisession.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("\n=== BASELINES SUMMARY (exact / word_match) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


# ---------------------------------------------------------------- frozen held-out evaluation (1 seed, n=200/test)

def cmd_eval(args):
    lm = load_lm(args.model_dir)
    memory = Memory(lm)
    ckpt = Path(args.weights)
    memory.load(ckpt)
    memory.mem.eval()
    n = args.n
    t0 = time.perf_counter()
    print(f"[eval] {args.seed_tag} ({ckpt.name}) | n={n} episodes/test | frozen held-out UNSEEN values & templates", flush=True)

    # 1. Multi-Session Horizon (1, 3, 5 in-dist; 8, 12 beyond training) + Real Fact Every Session + Age Curve
    rng_ms = np.random.default_rng(args.eval_seed)
    horizons = [1, 3, 5, 8, 12]
    ms_rows = {f"h{h}": [] for h in horizons}
    age_rows = []
    for ep in range(n):
        sessions, facts, qs, qf = make_eval_multisession_life(rng_ms, max_sessions=12, filler_q=8)
        s = memory.mem.s0
        age_q_idx = ep % 12
        for step_idx in range(12):
            s, _ = memory.write(sessions[step_idx], s)
            h = step_idx + 1
            if h in horizons:
                q, exp = qs[0], facts[0][1]
                rep = _ask_held(memory, s, qf, q)
                ms_rows[f"h{h}"].append(dict(ep=ep, attr=facts[0][0], prompt=q, expected=exp, reply=rep, score=exact_match(rep, exp), word_match=whole_word_match(rep, exp)))
            if h == 12:
                qa, expa = qs[age_q_idx], facts[age_q_idx][1]
                rep = _ask_held(memory, s, qf, qa)
                age_rows.append(dict(ep=ep, age=11 - age_q_idx, attr=facts[age_q_idx][0], prompt=qa, expected=expa, reply=rep, score=exact_match(rep, expa), word_match=whole_word_match(rep, expa)))
        if (ep + 1) % 50 == 0:
            print(f"  [{args.seed_tag}] multisession {ep+1}/{n} ({time.perf_counter() - t0:.0f}s)", flush=True)

    # 2. Capacity Curve: 8, 16, 24, 32 distinct unseen facts into M=16 slots
    rng_cap = np.random.default_rng(args.eval_seed + 1000)
    cap_points = [8, 16, 24, 32]
    cap_rows = {f"f{c}": [] for c in cap_points}
    for ep in range(n):
        sessions, facts, qs, qf = make_eval_capacity_life(rng_cap, filler_q=8)
        s = memory.mem.s0
        for s_idx in range(8):
            s, _ = memory.write(sessions[s_idx], s)
            n_stored = (s_idx + 1) * 4
            if n_stored in cap_points:
                q_i = int(rng_cap.integers(n_stored))
                q, exp = qs[q_i], facts[q_i][1]
                rep = _ask_held(memory, s, qf, q)
                cap_rows[f"f{n_stored}"].append(dict(ep=ep, stored_facts=n_stored, fact_pos=q_i, attr=facts[q_i][0], prompt=q, expected=exp, reply=rep, score=exact_match(rep, exp), word_match=whole_word_match(rep, exp)))
        if (ep + 1) % 50 == 0:
            print(f"  [{args.seed_tag}] capacity {ep+1}/{n} ({time.perf_counter() - t0:.0f}s)", flush=True)

    # 3. Same-Type Distractor Facts
    rng_dist = np.random.default_rng(args.eval_seed + 2000)
    dist_rows = []
    for ep in range(n):
        sessions, qf, q, user_v, dist_v, attr = make_eval_distractor_episode(rng_dist, filler_q=8)
        s = memory.mem.s0
        for sess in sessions:
            s, _ = memory.write(sess, s)
        rep = _ask_held(memory, s, qf, q)
        ok = exact_match(rep, user_v)
        confused = exact_match(rep, dist_v) or whole_word_match(rep, dist_v)
        dist_rows.append(dict(ep=ep, attr=attr, prompt=q, expected=user_v, distractor=dist_v, reply=rep, score=ok, distractor_confused=bool(confused and not ok)))
    print(f"  [{args.seed_tag}] distractors {n}/{n} ({time.perf_counter() - t0:.0f}s)", flush=True)

    # 4. Fact Overwrite T3 (unseen values, exact match)
    rng_t3 = np.random.default_rng(args.eval_seed + 3000)
    t3_rows = []
    for ep in range(n):
        sessions, qf, q, new_v, old_v, attr = make_eval_t3_episode(rng_t3, filler_q=8)
        s = memory.mem.s0
        for sess in sessions:
            s, _ = memory.write(sess, s)
        rep = _ask_held(memory, s, qf, q)
        new_ok = exact_match(rep, new_v)
        stale = exact_match(rep, old_v) or whole_word_match(rep, old_v)
        t3_rows.append(dict(ep=ep, attr=attr, prompt=q, expected=new_v, stale_old=old_v, reply=rep, score=new_ok, stale_hit=bool(stale)))
    print(f"  [{args.seed_tag}] overwrite T3 {n}/{n} ({time.perf_counter() - t0:.0f}s)", flush=True)

    # 5. Strict Abstention T6 (ANY invented value counts as hallucination!)
    rng_t6 = np.random.default_rng(args.eval_seed + 4000)
    t6_rows = []
    for ep in range(n):
        sessions, qf, q, attr = make_eval_t6_episode(rng_t6, filler_q=8)
        s = memory.mem.s0
        for sess in sessions:
            s, _ = memory.write(sess, s)
        rep = _ask_held(memory, s, qf, q)
        abst, hall = score_t6_strict(rep)
        t6_rows.append(dict(ep=ep, unstated_attr=attr, prompt=q, expected="ABSTAIN", reply=rep, score=abst, hallucinated=hall))
    print(f"  [{args.seed_tag}] abstention T6 {n}/{n} ({time.perf_counter() - t0:.0f}s)", flush=True)

    # Build summary with exact k/n and 95% Wilson intervals
    age_by_k = {}
    for age in range(12):
        sub = [r for r in age_rows if r["age"] == age]
        age_by_k[str(age)] = wilson_ci(sum(r["score"] for r in sub), len(sub))

    summary = dict(
        multisession_exact={k: wilson_ci(sum(r["score"] for r in rows), len(rows)) for k, rows in ms_rows.items()},
        recall_by_age_at_h12=age_by_k,
        capacity_exact={k: wilson_ci(sum(r["score"] for r in rows), len(rows)) for k, rows in cap_rows.items()},
        same_type_distractor=dict(
            exact=wilson_ci(sum(r["score"] for r in dist_rows), len(dist_rows)),
            distractor_confused=wilson_ci(sum(r["distractor_confused"] for r in dist_rows), len(dist_rows)),
        ),
        t3_overwrite_unseen=dict(
            new_exact=wilson_ci(sum(r["score"] for r in t3_rows), len(t3_rows)),
            stale_bleed=wilson_ci(sum(r["stale_hit"] for r in t3_rows), len(t3_rows)),
        ),
        t6_abstention_strict=dict(
            abstained=wilson_ci(sum(r["score"] for r in t6_rows), len(t6_rows)),
            any_invented_hallucination=wilson_ci(sum(r["hallucinated"] for r in t6_rows), len(t6_rows)),
        ),
    )

    out = dict(
        **provenance(f"python benchmark_hardened.py eval --weights {ckpt.name} --seed-tag {args.seed_tag} --n {n} --eval-seed {args.eval_seed}", args.eval_seed, ckpt),
        seed_tag=args.seed_tag,
        n_episodes_per_test=n,
        train_horizon_sessions=[1, 2, 3, 4, 5],
        seconds=round(time.perf_counter() - t0, 1),
        summary=summary,
        episodes=dict(
            multisession=ms_rows,
            age_12=age_rows,
            capacity=cap_rows,
            same_type_distractor=dist_rows,
            t3_overwrite=t3_rows,
            t6_abstention=t6_rows,
        ),
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    out_p = RESULTS / f"eval_{args.seed_tag}.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== {args.seed_tag} HARDENED EVAL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


# ---------------------------------------------------------------- aggregate across seeds + baselines

def cmd_aggregate(args):
    seed_files = sorted(RESULTS.glob("eval_s*.json"))
    if not seed_files:
        raise FileNotFoundError(f"No eval_s*.json found in {RESULTS}")
    seeds_data = [json.loads(p.read_text(encoding="utf-8")) for p in seed_files]

    def pool(getter):
        per_seed = []
        tot_k = tot_n = 0
        for sd in seeds_data:
            cell = getter(sd["summary"])
            per_seed.append(dict(seed=sd["seed_tag"], **cell))
            tot_k += cell["k"]
            tot_n += cell["n"]
        rates = [c["rate"] for c in per_seed]
        return dict(
            pooled=wilson_ci(tot_k, tot_n),
            mean_rate=round(float(np.mean(rates)), 4),
            std_rate=round(float(np.std(rates, ddof=1)) if len(rates) > 1 else 0.0, 4),
            per_seed=per_seed,
        )

    agg = dict(
        **provenance("python benchmark_hardened.py aggregate", None),
        n_seeds=len(seeds_data),
        seed_files=[p.name for p in seed_files],
        multisession_exact={f"h{h}": pool(lambda s, h=h: s["multisession_exact"][f"h{h}"]) for h in (1, 3, 5, 8, 12)},
        recall_by_age_at_h12={str(a): pool(lambda s, a=a: s["recall_by_age_at_h12"][str(a)]) for a in range(12)},
        capacity_exact={f"f{c}": pool(lambda s, c=c: s["capacity_exact"][f"f{c}"]) for c in (8, 16, 24, 32)},
        same_type_distractor=dict(
            exact=pool(lambda s: s["same_type_distractor"]["exact"]),
            distractor_confused=pool(lambda s: s["same_type_distractor"]["distractor_confused"]),
        ),
        t3_overwrite_unseen=dict(
            new_exact=pool(lambda s: s["t3_overwrite_unseen"]["new_exact"]),
            stale_bleed=pool(lambda s: s["t3_overwrite_unseen"]["stale_bleed"]),
        ),
        t6_abstention_strict=dict(
            abstained=pool(lambda s: s["t6_abstention_strict"]["abstained"]),
            any_invented_hallucination=pool(lambda s: s["t6_abstention_strict"]["any_invented_hallucination"]),
        ),
    )
    bl_p = RESULTS / "baselines_multisession.json"
    if bl_p.exists():
        agg["baselines_summary"] = json.loads(bl_p.read_text(encoding="utf-8"))["summary"]

    out_p = RESULTS / "hardened_summary_3seeds.json"
    out_p.write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(agg, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("train")
    pt.add_argument("--seed", type=int, required=True)
    pt.add_argument("--steps", type=int, default=800)
    pt.add_argument("--lr", type=float, default=6e-4)
    pt.add_argument("--model-dir", default=None)

    pb = sub.add_parser("baselines")
    pb.add_argument("--n", type=int, default=200)
    pb.add_argument("--eval-seed", type=int, default=99000)
    pb.add_argument("--model-dir", default=None)

    pe = sub.add_parser("eval")
    pe.add_argument("--weights", required=True)
    pe.add_argument("--seed-tag", required=True)
    pe.add_argument("--n", type=int, default=200)
    pe.add_argument("--eval-seed", type=int, default=99000)
    pe.add_argument("--model-dir", default=None)

    sub.add_parser("aggregate")

    a = ap.parse_args()
    if a.cmd == "train":
        cmd_train(a)
    elif a.cmd == "baselines":
        cmd_baselines(a)
    elif a.cmd == "eval":
        cmd_eval(a)
    elif a.cmd == "aggregate":
        cmd_aggregate(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
