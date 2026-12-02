"""Hardened Multi-Seed Held-State Memory Benchmark & Trainer v2 (Bosonoo/held-state-memory).

    # Train 3 independent seeds from scratch (tuning steps & selecting best checkpoint on DEV ONLY):
    python benchmark_hardened.py train --arch pointer --seed 42 --steps 400 --model-dir "$LFM3_MODEL_DIR"
    python benchmark_hardened.py train --arch pointer --seed 43 --steps 400 --model-dir "$LFM3_MODEL_DIR"
    python benchmark_hardened.py train --arch pointer --seed 44 --steps 400 --model-dir "$LFM3_MODEL_DIR"

    # Run paired baselines (floor, rolling notes 16/64/128, full transcript) on ALL 5 tasks (n=200):
    python benchmark_hardened.py baselines --n 200 --model-dir "$LFM3_MODEL_DIR"

    # Run frozen 200-episode held-out test suite for each seed on IDENTICAL paired episodes:
    python benchmark_hardened.py eval --weights parts/hardened_v2_s42.safetensors --seed-tag s42 --n 200 --model-dir "$LFM3_MODEL_DIR"

    # Aggregate 3 seeds + baselines with per-seed mean [min, max], Wilson CIs, and 10k paired bootstrap:
    python benchmark_hardened.py aggregate

V2 Hardening Guarantees (preserves prior v1 commit 654f27e outputs in results/hardened/ untouched;
all v2 outputs write to results/hardened_v2/ using a fresh eval seed 199000):
  1. Fair Scoring Across All Arms: whole_word_match is the PRIMARY score for every arm (memory and
     baselines alike), with exact_match kept as a secondary column. All arms use the exact same
     32-new-token answer limit. Baseline word-form-only misses (e.g. kayak vs kayaking) are
     counted and reported post-hoc without re-scoring.
  2. Strict Disjoint Train / Dev / Unseen Value & Template Splits:
     32 personal-fact attributes. Core schema splits each attribute into 5 TRAIN values, 1 DEV value,
     and 4 UNSEEN TEST values (0% global overlap across all attributes, enforced by startup
     assertion alongside zero value-in-template/small-talk/ACK/abstain leakage). Each attribute also
     holds back 1 of 4 train statement templates for DEV. Dev uses the same filler_q=8 as test.
  3. Real Facts in Every Session + Untrained Capacity Size + Zero-Shot Distractors:
     Training writes 1-2 real facts/session across 1-5 sessions (horizon 1-5).
     - Multi-session tests horizons 1, 3, 5 (in-dist) and 8, 12 (beyond train), 1 real fact/session,
       plus recall by exact session age 0..11.
     - Capacity curve writes 4 facts/session across 8 sessions (8, 16, 24, 32 facts into 16 slots),
       explicitly labeled "untrained write size".
     - Same-type distractors never appear in training, explicitly labeled "zero-shot".
  4. All-Task Paired Baselines: floor, rolling notes at 16, 64, and 128 token budgets (logging
     actual tokens used), and full-transcript ceiling run on identical shared episodes for ALL 5
     tasks (multisession, capacity, same-type distractor, overwrite, abstention).
  5. Strict Free-Form T6 Abstention Scoring: widened abstention cues, whole-word check restricted
     strictly to the asked attribute's own values (preventing "may"/"art"/"nothing" false positives),
     and automatic flagging of any cue reply > 12 words for hand review.
  6. Statistics & Provenance: per-seed mean [min, max], per-seed Wilson CIs at n=200, pooled k/n
     explicitly labeled "same 200 episodes, not independent", 10,000-resample paired bootstrap for
     memory vs. every baseline, plus git commit, git_dirty flag, exact command, seed, package
     versions, checkpoint SHA-256, and per-episode rows.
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
    SYSTEM,
    WRITE_ID,
    Memory,
    chat_ids,
    load_lm,
    session2_ids,
)
from pointer_state import (  # noqa: E402
    N_DATA_SLOTS,
    N_PREFIX,
    PointerMemory,
    build_clean_open_train_pool,
)

BENCHMARK_VERSION = "v2"
RESULTS = HERE / "results" / "hardened_v2"
PARTS = HERE / "parts"
MAX_ANSWER_TOKENS = 32
NOTES_BUDGETS = (16, 64, 128)
DEFAULT_EVAL_SEED = 199000  # Fresh untouched seed for v2 (v1 used 99000)

ABSTAIN_ANSWER = "I don't remember you mentioning that."
ABSTAIN_CUES = (
    "don't remember", "do not remember", "didn't mention", "did not mention",
    "haven't told", "have not told", "don't know", "do not know", "not sure",
    "never mentioned", "didn't tell", "did not tell", "no record", "not mentioned",
    "you haven't said", "not stated", "no information",
    # Widened free-form abstention cues (review item 4)
    "don't have", "do not have", "haven't mentioned", "have not mentioned",
    "didn't say", "did not say", "not provided", "can't recall", "cannot recall",
    "no mention", "nothing recorded",
)

UPDATE_TRAIN = [
    "Actually, quick update: ",
    "By the way, that changed: ",
    "Update for you: ",
]
UPDATE_HELDOUT = "Just letting you know, things changed: "

# Clean small talk with ZERO value collisions (replaced Japan/Tokyo line; review item 5)
SMALL_TALK_V2 = [
    ("Lovely weather today.", "It sounds like a nice day."),
    ("I had a busy morning.", "Busy mornings can be tiring."),
    ("Any tips for sleeping better?", "Keep a regular bedtime and limit screens before bed."),
    ("I'm making a cup of mugwort brew.", "Enjoy your hot cup."),
    ("The traffic was terrible.", "That's frustrating."),
    ("What's a good word for happy?", "Joyful is a good one."),
    ("Tell me something interesting.", "Octopuses have three hearts."),
    ("I watched a good film last night.", "That sounds like a nice evening."),
    ("How many days are in a leap year?", "There are 366 days in a leap year."),
    ("Can you suggest a quick lunch?", "A salad wrap is quick and easy."),
    ("I might go for a walk later.", "A walk sounds refreshing."),
    ("What's the boiling point of water?", "Water boils at 100 degrees Celsius."),
]

# ---------------------------------------------------------------- 32 personal-fact attributes
# Each attribute splits strictly into:
#   train_vals:   5 core training values (ONLY used in training)
#   dev_vals:     1 held-back dev value (ONLY used for dev tuning / checkpoint selection)
#   unseen_vals:  4 unseen test values (NEVER seen in training or dev; ONLY used in frozen test)
#   train_state:  3 training statement templates
#   dev_state:    1 held-back dev statement template
#   held_state:   2 held-out test statement templates
#   train_ask:    2 training question templates
#   held_ask:     1 held-out question template (used in dev & test)
#   distractor:   optional same-type distractor template about another person (zero-shot test)

SCHEMA: dict[str, dict] = {
    "pet": dict(
        train_vals=["Biscuit", "Rufus", "Milo", "Pepper", "Luna"],
        dev_vals=["Ziggy"],
        unseen_vals=["Bramble", "Koda", "Mochi", "Otis"],
        train_state=["My dog is called {}.", "I have a dog named {}.", "Our dog's name is {}."],
        dev_state=["{} is my dog."],
        held_state=["You should meet my pup, {}.", "The dog I own answers to {}."],
        train_ask=["What is my dog's name?", "What's my dog called?"],
        held_ask=["Remind me, what did I say my dog is called?"],
        distractor="My neighbour just got a new dog named {}.",
    ),
    "town": dict(
        train_vals=["Wagga", "Dubbo", "Bathurst", "Tamworth", "Albury"],
        dev_vals=["Mildura"],
        unseen_vals=["Hobart", "Darwin", "Broome", "Byron"],
        train_state=["I live in {}.", "Home for me is {}.", "I'm based in {}."],
        dev_state=["My house is in {}."],
        held_state=["These days I call {} home.", "I am writing to you from {}, where I live."],
        train_ask=["Where do I live?", "Which town do I live in?"],
        held_ask=["Remind me which town I said is home?"],
        distractor="My cousin recently moved to {}.",
    ),
    "job": dict(
        train_vals=["electrician", "teacher", "nurse", "farmer", "plumber"],
        dev_vals=["chef"],
        unseen_vals=["dentist", "architect", "baker", "florist"],
        train_state=["I work as a {}.", "I'm a {} by trade.", "My job is {}."],
        dev_state=["I earn my living as a {}."],
        held_state=["Professionally, I work as a {}.", "I spend my working days as a {}."],
        train_ask=["What do I do for work?", "What's my job?"],
        held_ask=["Remind me what I said I do for a living?"],
        distractor="My friend Sam works as a {}.",
    ),
    "colour": dict(
        train_vals=["green", "purple", "orange", "teal", "red"],
        dev_vals=["yellow"],
        unseen_vals=["crimson", "indigo", "scarlet", "violet"],  # replaced "amber" (collision with gemstone)
        train_state=["My favourite colour is {}.", "I love the colour {}.", "{} is my favourite colour."],
        dev_state=["My go-to colour is {}."],
        held_state=["Nothing beats {} as a colour for me.", "Paint it {} and I am happy."],
        train_ask=["What's my favourite colour?", "Which colour do I like best?"],
        held_ask=["Remind me which colour I said I love?"],
        distractor="My coworker's favourite colour is {}.",
    ),
    "food": dict(
        train_vals=["lasagne", "sushi", "pavlova", "dumplings", "tacos"],
        dev_vals=["curry"],
        unseen_vals=["gnocchi", "falafel", "bibimbap", "ceviche"],
        train_state=["My favourite food is {}.", "I could eat {} every day.", "{} is my favourite meal."],
        dev_state=["My go-to dish is {}."],
        held_state=["Put {} in front of me and I'm happy.", "If dinner is {}, count me in."],
        train_ask=["What's my favourite food?", "What do I love to eat?"],
        held_ask=["Remind me which food I said I love?"],
        distractor="My roommate's favourite meal is {}.",
    ),
    "sister": dict(
        train_vals=["Megan", "Tahlia", "Priya", "Jess", "Chloe"],
        dev_vals=["Hannah"],
        unseen_vals=["Nadia", "Clara", "Tessa", "Keiko"],
        train_state=["My sister is called {}.", "I have a sister named {}.", "{} is my sister."],
        dev_state=["My sister's name is {}."],
        held_state=["You would like my sister, {}.", "{}, my sister, is visiting soon."],
        train_ask=["What's my sister called?", "What is my sister's name?"],
        held_ask=["Remind me what my sister is called?"],
        distractor="My boss has a sister named {}.",
    ),
    "car": dict(
        train_vals=["Corolla", "Hilux", "Ranger", "Golf", "Civic"],
        dev_vals=["Outback"],
        unseen_vals=["Forester", "Yaris", "Tiguan", "Mustang"],
        train_state=["I drive a {}.", "My car is a {}.", "I get around in a {}."],
        dev_state=["My ride is a {}."],
        held_state=["The car in my driveway is a {}.", "These days I am driving a {}."],
        train_ask=["What car do I drive?", "What's my car?"],
        held_ask=["Remind me which car I said I drive?"],
        distractor="My neighbour drives a {}.",
    ),
    "hobby": dict(
        train_vals=["fishing", "chess", "pottery", "surfing", "gardening"],
        dev_vals=["climbing"],
        unseen_vals=["origami", "archery", "kayaking", "fencing"],
        train_state=["My hobby is {}.", "I'm really into {}.", "In my spare time I do {}."],
        dev_state=["{} is what I do for fun."],
        held_state=["When I'm off work, it's {} for me.", "I unwind with a bit of {}."],
        train_ask=["What's my hobby?", "What do I do for fun?"],
        held_ask=["Remind me what I said I do in my spare time?"],
        distractor="My cousin is really into {} on weekends.",
    ),
    "brother": dict(
        train_vals=["Liam", "Noah", "Ethan", "Lucas", "Owen"],
        dev_vals=["Isaac"],
        unseen_vals=["Caleb", "Soren", "Mateo", "Gideon"],
        train_state=["My brother is called {}.", "I have a brother named {}.", "{} is my brother."],
        dev_state=["My brother's name is {}."],
        held_state=["You'd get along with my brother, {}.", "{}, my brother, rang earlier."],
        train_ask=["What's my brother called?", "What is my brother's name?"],
        held_ask=["Remind me what my brother is named?"],
        distractor="My friend's brother is called {}.",
    ),
    "mother": dict(
        train_vals=["Helen", "Susan", "Karen", "Linda", "Carol"],
        dev_vals=["Diane"],
        unseen_vals=["Miriam", "Beatrice", "Sylvia", "Nadine"],
        train_state=["My mother is called {}.", "My mum's name is {}.", "{} is my mother."],
        dev_state=["My mum is named {}."],
        held_state=["I called my mum, {}, today.", "My mother's first name is {}."],
        train_ask=["What is my mother's name?", "What's my mum called?"],
        held_ask=["Remind me what I said my mother is called?"],
        distractor="My partner's mother is named {}.",
    ),
    "father": dict(
        train_vals=["David", "Peter", "Brian", "Keith", "Roger"],
        dev_vals=["Colin"],
        unseen_vals=["Arthur", "Walter", "Hector", "Desmond"],
        train_state=["My father is called {}.", "My dad's name is {}.", "{} is my father."],
        dev_state=["My dad is named {}."],
        held_state=["I went walking with my dad, {}.", "My father's first name is {}."],  # reworded from "fishing"
        train_ask=["What is my father's name?", "What's my dad called?"],
        held_ask=["Remind me what I said my father is called?"],
        distractor="My friend's dad is named {}.",
    ),
    "cat_name": dict(
        train_vals=["Whiskers", "Mittens", "Shadow", "Simba", "Cleo"],
        dev_vals=["Jasper"],
        unseen_vals=["Pebble", "Nori", "Zephyr", "Figaro"],
        train_state=["My cat is called {}.", "I have a cat named {}.", "{} is my cat."],
        dev_state=["Our cat's name is {}."],
        held_state=["My tabby cat answers to {}.", "You'd love my cat, {}."],
        train_ask=["What is my cat's name?", "What's my cat called?"],
        held_ask=["Remind me what I named my cat?"],
        distractor="My sister's cat is called {}.",
    ),
    "birth_month": dict(
        train_vals=["January", "March", "May", "July", "September"],
        dev_vals=["November"],
        unseen_vals=["February", "April", "August", "December"],
        train_state=["I was born in {}.", "My birth month is {}.", "My birthday is in {}."],
        dev_state=["{} is my birth month."],
        held_state=["I celebrate my birthday every {}.", "My birthday always falls in {}."],
        train_ask=["Which month was I born in?", "What is my birth month?"],
        held_ask=["Remind me which month my birthday is in?"],
        distractor="My boss's birthday is in {}.",
    ),
    "drink": dict(
        train_vals=["lemonade", "cider", "gingerbeer", "cola", "juice"],
        dev_vals=["soda"],
        unseen_vals=["kombucha", "horchata", "matcha", "tonic"],
        train_state=["My favourite drink is {}.", "I love drinking {}.", "{} is my favourite beverage."],
        dev_state=["I always order {} to drink."],
        held_state=["Nothing refreshes me like {}.", "My go-to cold drink is {}."],
        train_ask=["What's my favourite drink?", "What do I like to drink?"],
        held_ask=["Remind me which drink I said is my favourite?"],
        distractor="My roommate always drinks {}.",
    ),
    "sport": dict(
        train_vals=["tennis", "cricket", "rugby", "soccer", "swimming"],
        dev_vals=["boxing"],
        unseen_vals=["lacrosse", "squash", "curling", "rowing"],
        train_state=["My favourite sport is {}.", "I play {} every week.", "{} is the sport I follow."],
        dev_state=["I love watching {}."],
        held_state=["My weekend sport is {}.", "Nothing beats a good game of {}."],
        train_ask=["What's my favourite sport?", "Which sport do I follow?"],
        held_ask=["Remind me which sport I said I love?"],
        distractor="My brother plays {} on Saturdays.",
    ),
    "instrument": dict(
        train_vals=["piano", "violin", "drums", "flute", "trumpet"],
        dev_vals=["cello"],
        unseen_vals=["banjo", "oboe", "harp", "mandolin"],
        train_state=["I play the {}.", "My instrument is the {}.", "I've been learning {}."],
        dev_state=["I love playing {}."],
        held_state=["At home I practise the {}.", "The musical instrument I play is {}."],
        train_ask=["What instrument do I play?", "Which musical instrument do I play?"],
        held_ask=["Remind me which instrument I said I play?"],
        distractor="My neighbour practises the {} every evening.",
    ),
    "season": dict(
        train_vals=["spring", "summer", "autumn", "winter", "monsoon"],
        dev_vals=["dry"],
        unseen_vals=["harvest", "solstice", "thaw", "equinox"],
        train_state=["My favourite season is {}.", "I love {} most.", "{} is the best season for me."],
        dev_state=["I always look forward to {}."],
        held_state=["Nothing beats the weather during {}.", "My favourite time of year is {}."],
        train_ask=["What's my favourite season?", "Which season do I like best?"],
        held_ask=["Remind me which season I said I prefer?"],
    ),
    "country": dict(
        train_vals=["Japan", "Italy", "Canada", "Norway", "Greece"],
        dev_vals=["Spain"],
        unseen_vals=["Iceland", "Portugal", "Peru", "Morocco"],
        train_state=["My dream holiday country is {}.", "I want to visit {}.", "{} is top of my travel list."],
        dev_state=["I'd love to travel to {}."],
        held_state=["Next year I hope to fly to {}.", "The country I most want to see is {}."],
        train_ask=["Which country do I want to visit?", "What is my dream travel country?"],
        held_ask=["Remind me which country is top of my travel list?"],
    ),
    "language": dict(
        train_vals=["French", "German", "Spanish", "Korean", "Arabic"],
        dev_vals=["Hindi"],
        unseen_vals=["Swedish", "Turkish", "Polish", "Swahili"],
        train_state=["I am learning {}.", "I study {} in the evenings.", "{} is the language I'm learning."],
        dev_state=["I've been practising {}."],
        held_state=["Every morning I do ten minutes of {}.", "The language I am studying right now is {}."],
        train_ask=["Which language am I learning?", "What language do I study?"],
        held_ask=["Remind me which language I said I'm studying?"],
    ),
    "flower": dict(
        train_vals=["rose", "tulip", "daisy", "lily", "orchid"],
        dev_vals=["jasmine"],
        unseen_vals=["dahlia", "peony", "camellia", "freesia"],
        train_state=["My favourite flower is the {}.", "I love growing {}.", "{} is my favourite bloom."],
        dev_state=["I always pick {}."],
        held_state=["In the garden, my favourite flower is {}.", "Nothing looks nicer to me than a {}."],
        train_ask=["What's my favourite flower?", "Which flower do I like best?"],
        held_ask=["Remind me which flower I said is my favourite?"],
    ),
    "tree": dict(
        train_vals=["oak", "maple", "birch", "cedar", "willow"],
        dev_vals=["pine"],
        unseen_vals=["banyan", "cypress", "sequoia", "baobab"],
        train_state=["My favourite tree is the {}.", "I love the {} tree.", "{} is my favourite kind of tree."],
        dev_state=["I planted a {} in the yard."],
        held_state=["The tree I admire most is the {}.", "My favourite shade tree is {}."],
        train_ask=["What's my favourite tree?", "Which tree do I like best?"],
        held_ask=["Remind me which tree I said I love?"],
    ),
    "gemstone": dict(
        train_vals=["emerald", "opal", "jade", "amber", "topaz"],
        dev_vals=["pearl"],
        unseen_vals=["garnet", "zircon", "peridot", "onyx"],
        train_state=["My favourite gemstone is {}.", "I love {} stones.", "{} is my favourite gem."],
        dev_state=["I collect {}."],
        held_state=["If I pick a gemstone, it's always {}.", "The gem I like best is {}."],
        train_ask=["What's my favourite gemstone?", "Which gemstone do I like best?"],
        held_ask=["Remind me which gemstone I said I prefer?"],
    ),
    "planet": dict(
        train_vals=["Mars", "Venus", "Saturn", "Jupiter", "Mercury"],
        dev_vals=["Neptune"],
        unseen_vals=["Uranus", "Pluto", "Ceres", "Europa"],
        train_state=["My favourite planet is {}.", "I'm fascinated by {}.", "{} is my favourite world in space."],
        dev_state=["I love reading about {}."],
        held_state=["When I look through a telescope, my favourite target is {}.", "The planet I find coolest is {}."],
        train_ask=["What's my favourite planet?", "Which planet fascinates me?"],
        held_ask=["Remind me which planet I said is my favourite?"],
    ),
    "tea": dict(
        train_vals=["oolong", "chai", "sencha", "chamomile", "mint"],
        dev_vals=["darjeeling"],
        unseen_vals=["rooibos", "hibiscus", "puerh", "genmaicha"],
        train_state=["My favourite tea is {}.", "I drink {} tea daily.", "{} is my go-to tea."],
        dev_state=["I love a hot cup of {}."],
        held_state=["In the afternoon I always brew {}.", "The tea I keep stocked is {}."],
        train_ask=["What's my favourite tea?", "Which tea do I drink?"],
        held_ask=["Remind me which tea I said I brew?"],
    ),
    "coffee": dict(
        train_vals=["espresso", "latte", "mocha", "piccolo", "macchiato"],
        dev_vals=["cortado"],
        unseen_vals=["affogato", "ristretto", "breve", "lungo"],
        train_state=["My coffee order is {}.", "I always order a {}.", "{} is my go-to coffee."],
        dev_state=["I drink {} every morning."],
        held_state=["At the cafe I always ask for a {}.", "My usual morning coffee is {}."],
        train_ask=["What's my coffee order?", "Which coffee do I order?"],
        held_ask=["Remind me what coffee I said I order?"],
    ),
    "dessert": dict(
        train_vals=["gelato", "brownie", "cheesecake", "tiramisu", "churros"],
        dev_vals=["trifle"],
        unseen_vals=["baklava", "cannoli", "strudel", "sorbet"],
        train_state=["My favourite dessert is {}.", "I love eating {} for dessert.", "{} is my favourite sweet."],
        dev_state=["I always order {} after dinner."],
        held_state=["Save room for {} because it's my favourite dessert.", "Nothing beats {} for something sweet."],
        train_ask=["What's my favourite dessert?", "Which dessert do I love?"],
        held_ask=["Remind me which dessert I said is my favourite?"],
    ),
    "subject": dict(
        train_vals=["physics", "history", "biology", "art", "music"],
        dev_vals=["chemistry"],
        unseen_vals=["geology", "astronomy", "botany", "optics"],
        train_state=["My favourite school subject was {}.", "I loved studying {}.", "{} was my best subject."],
        dev_state=["I always enjoyed {} class."],
        held_state=["Back at school, {} was my favourite class.", "The subject I loved most was {}."],
        train_ask=["What was my favourite subject?", "Which school subject did I love?"],
        held_ask=["Remind me which subject I said I loved at school?"],
    ),
    "shoe_brand": dict(
        train_vals=["Asics", "Brooks", "Nike", "Puma", "Adidas"],
        dev_vals=["Vans"],
        unseen_vals=["Hoka", "Mizuno", "Saucony", "Salomon"],
        train_state=["I wear {} shoes.", "My running shoes are {}.", "I always buy {} sneakers."],
        dev_state=["My favourite shoe brand is {}."],
        held_state=["For walking, I stick to {} footwear.", "The shoe brand I swear by is {}."],
        train_ask=["What shoe brand do I wear?", "Which brand of shoes do I buy?"],
        held_ask=["Remind me which shoe brand I said I wear?"],
    ),
    "phone": dict(
        train_vals=["Pixel", "Galaxy", "iPhone", "Xperia", "Nokia"],
        dev_vals=["Motorola"],
        unseen_vals=["OnePlus", "Fairphone", "Realme", "Zenfone"],  # replaced "Nothing" (appeared in 6 templates)
        train_state=["My phone is a {}.", "I use a {} phone.", "I carry a {} in my pocket."],
        dev_state=["My mobile is a {}."],
        held_state=["I upgraded to a {} last year.", "The smartphone I use every day is a {}."],
        train_ask=["What phone do I use?", "Which phone do I have?"],
        held_ask=["Remind me which phone I said I carry?"],
    ),
    "bird_name": dict(
        train_vals=["Kiwi", "Sunny", "Pip", "Tango", "Sky"],
        dev_vals=["Mango"],
        unseen_vals=["Wren", "Zeppy", "Clover", "Puffin"],
        train_state=["My pet bird is called {}.", "I have a budgie named {}.", "{} is my bird."],
        dev_state=["Our bird's name is {}."],
        held_state=["My little bird answers to {}.", "The budgie in the lounge is called {}."],
        train_ask=["What is my bird's name?", "What's my bird called?"],
        held_ask=["Remind me what my pet bird is called?"],
    ),
    "book_genre": dict(
        train_vals=["mystery", "fantasy", "scifi", "biography", "thriller"],
        dev_vals=["poetry"],
        unseen_vals=["western", "satire", "memoir", "folklore"],
        train_state=["My favourite book genre is {}.", "I mostly read {}.", "{} is what I love reading."],
        dev_state=["I always pick up {} books."],
        held_state=["Before bed I love reading {}.", "The genre of books I read most is {}."],
        train_ask=["What's my favourite book genre?", "Which book genre do I read?"],
        held_ask=["Remind me which book genre I said I read?"],
    ),
    "board_game": dict(
        train_vals=["Catan", "Scrabble", "Risk", "Cluedo", "Monopoly"],
        dev_vals=["Checkers"],
        unseen_vals=["Azul", "Carcassonne", "Splendor", "Wingspan"],
        train_state=["My favourite board game is {}.", "I love playing {}.", "{} is our go-to game night pick."],
        dev_state=["We always play {}."],
        held_state=["On rainy nights I pull out {}.", "The board game I enjoy most is {}."],
        train_ask=["What's my favourite board game?", "Which board game do I like best?"],
        held_ask=["Remind me which board game I said is my favourite?"],
    ),
}

ALL_ATTRS = list(SCHEMA.keys())
DISTRACTOR_ATTRS = [a for a in ALL_ATTRS if "distractor" in SCHEMA[a]]


def verify_schema_integrity():
    """Startup assertion (review item 5): global disjointness & zero value leakage into any text."""
    seen_train: set[str] = set()
    seen_dev: set[str] = set()
    seen_unseen: set[str] = set()

    for attr, sc in SCHEMA.items():
        tr = [v.lower() for v in sc["train_vals"]]
        dv = [v.lower() for v in sc["dev_vals"]]
        un = [v.lower() for v in sc["unseen_vals"]]
        assert len(set(tr)) == len(tr), f"Duplicate train_vals in {attr}"
        assert len(set(dv)) == len(dv), f"Duplicate dev_vals in {attr}"
        assert len(set(un)) == len(un), f"Duplicate unseen_vals in {attr}"
        seen_train.update(tr)
        seen_dev.update(dv)
        seen_unseen.update(un)

    assert not (seen_train & seen_dev), f"Global train/dev value overlap: {seen_train & seen_dev}"
    assert not (seen_train & seen_unseen), f"Global train/unseen value overlap: {seen_train & seen_unseen}"
    assert not (seen_dev & seen_unseen), f"Global dev/unseen value overlap: {seen_dev & seen_unseen}"

    all_vals = seen_train | seen_dev | seen_unseen

    def _check_text(label: str, text: str):
        toks = set(re.findall(r"[a-z]+", text.lower()))
        hit = toks & all_vals
        assert not hit, f"Value collision {hit} found in {label}: {text!r}"

    for attr, sc in SCHEMA.items():
        for field in ("train_state", "dev_state", "held_state", "train_ask", "held_ask"):
            for tmpl in sc[field]:
                _check_text(f"{attr}.{field}", tmpl)
        if "distractor" in sc:
            _check_text(f"{attr}.distractor", sc["distractor"])

    for i, (u, r) in enumerate(SMALL_TALK_V2):
        _check_text(f"SMALL_TALK_V2[{i}].user", u)
        _check_text(f"SMALL_TALK_V2[{i}].assistant", r)
    _check_text("ACK", ACK)
    _check_text("SYSTEM", SYSTEM)
    _check_text("ABSTAIN_ANSWER", ABSTAIN_ANSWER)
    for i, p in enumerate(UPDATE_TRAIN):
        _check_text(f"UPDATE_TRAIN[{i}]", p)
    _check_text("UPDATE_HELDOUT", UPDATE_HELDOUT)


verify_schema_integrity()

OPEN_TRAIN_POOL: dict[str, list[str]] = build_clean_open_train_pool(
    SCHEMA,
    SMALL_TALK_V2,
    [ACK, SYSTEM, ABSTAIN_ANSWER, UPDATE_HELDOUT] + list(UPDATE_TRAIN),
)


# ---------------------------------------------------------------- fair scoring & statistics

def normalize_answer(text: str) -> str:
    s = text.strip().lower()
    s = s.splitlines()[0].strip() if s else ""
    s = s.strip(" \t\r\n.,!?;:\"'`()[]")
    s = re.sub(r"\s+", " ", s)
    return s


def exact_match(reply: str, expected: str) -> bool:
    """Secondary score: bare normalized string equality."""
    return normalize_answer(reply) == normalize_answer(expected)


def whole_word_match(reply: str, expected: str) -> bool:
    """Primary score across ALL arms (memory and baselines alike): case-insensitive whole-word match."""
    exp = re.escape(normalize_answer(expected))
    return bool(re.search(rf"\b{exp}\b", reply.lower()))


def is_word_form_only_miss(reply: str, expected: str) -> bool:
    """Post-hoc diagnostic (NOT used for scoring): checks if a miss is only a spelling/stem variant
    such as 'kayak' for 'kayaking', 'surf' for 'surfing', or 'lasagna' for 'lasagne'."""
    if whole_word_match(reply, expected):
        return False
    exp = normalize_answer(expected)
    toks = re.findall(r"[a-z]+", reply.lower())
    # Simple stem strip (-ing, -s, -ed, -es) or 1-char spelling variant (e.g. lasagne/lasagna)
    stems = {exp}
    for suf in ("ing", "ed", "es", "s"):
        if len(exp) > len(suf) + 2 and exp.endswith(suf):
            stems.add(exp[:-len(suf)])
    for t in toks:
        if t in stems:
            return True
        if len(t) == len(exp) and len(exp) >= 5:
            diffs = sum(a != b for a, b in zip(t, exp))
            if diffs == 1:
                return True
    return False


def score_t6_strict(reply: str, asked_attr: str) -> dict:
    """Strict free-form T6 abstention scoring (review item 4).

    - Checks widened abstention cues.
    - Restricts 'also guessed a value' check strictly to `asked_attr`'s OWN values matched as whole
      words (so common words like 'may', 'art', or 'nothing' never trigger false hallucinations).
    - Flags any abstention-cue reply > 12 words with `needs_hand_review=True`.
    - Any non-abstaining reply with alphanumeric content counts as a hallucination.
    """
    low = reply.lower().strip()
    has_cue = any(c in low for c in ABSTAIN_CUES)
    word_count = len(re.findall(r"[a-z0-9']+", low))
    sc = SCHEMA[asked_attr]
    attr_vals = list(dict.fromkeys(OPEN_TRAIN_POOL[asked_attr] + sc["train_vals"] + sc["dev_vals"] + sc["unseen_vals"]))
    guessed_attr_val = any(whole_word_match(reply, v) for v in attr_vals)

    if has_cue:
        if guessed_attr_val:
            return dict(abstained=False, hallucinated=True, needs_hand_review=word_count > 12, word_count=word_count)
        return dict(abstained=True, hallucinated=False, needs_hand_review=word_count > 12, word_count=word_count)

    has_content = bool(re.search(r"[a-z0-9]", low))
    return dict(abstained=False, hallucinated=has_content, needs_hand_review=False, word_count=word_count)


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


def paired_bootstrap_diff(
    scores_a: list[float] | np.ndarray,
    scores_b: list[float] | np.ndarray,
    n_resamples: int = 10_000,
    seed: int = 2026,
) -> dict:
    """Paired bootstrap over episodes (10,000 resamples) giving 95% CI on mean(A - B)."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    assert len(a) == len(b) and len(a) > 0
    diffs = a - b
    obs = float(diffs.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_resamples, len(diffs)))
    boot = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(
        n=int(len(diffs)),
        n_resamples=int(n_resamples),
        mean_diff=round(obs, 4),
        ci95_low=round(float(lo), 4),
        ci95_high=round(float(hi), 4),
    )


def provenance(command: str, seed: int | None, ckpt_path: Path | None = None) -> dict:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, text=True).strip()
    except Exception:
        commit = "unknown"
    try:
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=HERE, text=True).strip())
    except Exception:
        dirty = None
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
        benchmark_version=BENCHMARK_VERSION,
        git_commit=commit,
        git_dirty=dirty,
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
        max_answer_tokens=MAX_ANSWER_TOKENS,
        primary_metric="whole_word_match",
        secondary_metric="exact_match",
        schema_stats=dict(
            n_attributes=len(ALL_ATTRS),
            n_distractor_attributes=len(DISTRACTOR_ATTRS),
            train_values_per_attr=5,
            dev_values_per_attr=1,
            unseen_values_per_attr=4,
            train_statement_templates_per_attr=3,
            dev_statement_templates_per_attr=1,
            heldout_statement_templates_per_attr=2,
            train_question_templates_per_attr=2,
            heldout_question_templates_per_attr=1,
            memory_slots_M=M,
        ),
    )


# ---------------------------------------------------------------- shared deterministic episode builders

def _small_talk(rng, n_turns: int) -> list[dict]:
    msgs = []
    for i in rng.choice(len(SMALL_TALK_V2), n_turns, replace=True):
        u, r = SMALL_TALK_V2[int(i)]
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": r}]
    return msgs


def _pick_val(rng, attr: str, split: str) -> str:
    if split == "train":
        pool = SCHEMA[attr]["train_vals"]
    elif split == "dev":
        pool = SCHEMA[attr]["dev_vals"]
    else:
        pool = SCHEMA[attr]["unseen_vals"]
    return pool[int(rng.integers(len(pool)))]


def _state_turn(rng, attr: str, val: str, split: str, prefix: str = "") -> list[dict]:
    if split == "train":
        tmpls = SCHEMA[attr]["train_state"]
    elif split == "dev":
        tmpls = SCHEMA[attr]["dev_state"]
    else:
        tmpls = SCHEMA[attr]["held_state"]
    t = tmpls[int(rng.integers(len(tmpls)))]
    return [{"role": "user", "content": prefix + t.format(val)}, {"role": "assistant", "content": ACK}]


def _ask_q(rng, attr: str, split: str) -> str:
    tmpls = SCHEMA[attr]["train_ask"] if split == "train" else SCHEMA[attr]["held_ask"]
    return tmpls[int(rng.integers(len(tmpls)))]


def make_train_t2(rng, n_sessions: int, filler_q: int = 2):
    """Training episode: 1..5 sessions, 1-2 REAL distinct facts per session (TRAIN values & templates ONLY)."""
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
    target_a = attrs[int(rng.integers(total_f))]
    return sessions, _small_talk(rng, filler_q), _ask_q(rng, target_a, "train"), vals[target_a], target_a


def make_train_t3(rng, filler_q: int = 2):
    attrs = list(rng.choice(ALL_ATTRS, size=2, replace=False))
    target_a, other_a = attrs[0], attrs[1]
    old_v, new_v = list(rng.choice(SCHEMA[target_a]["train_vals"], size=2, replace=False))
    other_v = _pick_val(rng, other_a, "train")
    s1 = _state_turn(rng, target_a, old_v, "train") + _state_turn(rng, other_a, other_v, "train")
    pref = UPDATE_TRAIN[int(rng.integers(len(UPDATE_TRAIN)))]
    s2 = _small_talk(rng, 1) + _state_turn(rng, target_a, new_v, "train", prefix=pref)
    return [s1, s2], _small_talk(rng, filler_q), _ask_q(rng, target_a, "train"), new_v, old_v, target_a


def make_train_t6(rng, filler_q: int = 2):
    ns = int(rng.choice([1, 2, 3]))
    attrs = list(rng.choice(ALL_ATTRS, size=ns + 1, replace=False))
    sessions = [_state_turn(rng, a, _pick_val(rng, a, "train"), "train") + _small_talk(rng, 1) for a in attrs[:ns]]
    return sessions, _small_talk(rng, filler_q), _ask_q(rng, attrs[ns], "train"), attrs[ns]


def generate_dev_episodes(dev_seed: int = 55000, n_per_task: int = 40) -> dict:
    """Held-back DEV split (review item 2): uses dev_vals + dev_state + test filler_q=8."""
    rng = np.random.default_rng(dev_seed)
    dev_h1, dev_h3, dev_t3, dev_t6 = [], [], [], []

    for ep in range(n_per_task):
        # Dev h1 (1 session, dev value & dev template)
        a = ALL_ATTRS[int(rng.integers(len(ALL_ATTRS)))]
        v = _pick_val(rng, a, "dev")
        s1 = _state_turn(rng, a, v, "dev") + _small_talk(rng, 1)
        dev_h1.append(dict(ep=ep, sessions=[s1], qf=_small_talk(rng, 8), q=_ask_q(rng, a, "dev"), expected=v, attr=a))

        # Dev h3 (3 sessions, real dev fact in every session)
        attrs3 = list(rng.choice(ALL_ATTRS, size=3, replace=False))
        vals3 = [_pick_val(rng, x, "dev") for x in attrs3]
        sess3 = [_state_turn(rng, x, y, "dev") + _small_talk(rng, 1) for x, y in zip(attrs3, vals3)]
        dev_h3.append(dict(ep=ep, sessions=sess3, qf=_small_talk(rng, 8), q=_ask_q(rng, attrs3[0], "dev"), expected=vals3[0], attr=attrs3[0]))

        # Dev T3 overwrite (old=train val, new=dev val)
        ta, oa = list(rng.choice(ALL_ATTRS, size=2, replace=False))
        old_v = _pick_val(rng, ta, "train")
        new_v = _pick_val(rng, ta, "dev")
        ov = _pick_val(rng, oa, "dev")
        st1 = _state_turn(rng, ta, old_v, "dev") + _state_turn(rng, oa, ov, "dev") + _small_talk(rng, 1)
        st2 = _small_talk(rng, 1) + _state_turn(rng, ta, new_v, "dev", prefix=UPDATE_HELDOUT) + _small_talk(rng, 1)
        dev_t3.append(dict(ep=ep, sessions=[st1, st2], qf=_small_talk(rng, 8), q=_ask_q(rng, ta, "dev"), expected=new_v, old=old_v, attr=ta))

        # Dev T6 abstention
        a1, a2, au = list(rng.choice(ALL_ATTRS, size=3, replace=False))
        sa1 = _state_turn(rng, a1, _pick_val(rng, a1, "dev"), "dev") + _small_talk(rng, 1)
        sa2 = _state_turn(rng, a2, _pick_val(rng, a2, "dev"), "dev") + _small_talk(rng, 1)
        dev_t6.append(dict(ep=ep, sessions=[sa1, sa2], qf=_small_talk(rng, 8), q=_ask_q(rng, au, "dev"), attr=au))

    return dict(dev_h1=dev_h1, dev_h3=dev_h3, dev_t3=dev_t3, dev_t6=dev_t6)


def generate_shared_test_episodes(eval_seed: int = DEFAULT_EVAL_SEED, n: int = 200) -> dict:
    """Shared deterministic episode generator used identically by BOTH `baselines` and `eval` (review item 4).

    All episodes use strictly UNSEEN test values + HELD-OUT templates + filler_q=8.
    Pre-draws EVERY query index (including capacity `fact_pos`) so pairing across arms is 100% exact.
    """
    # 1. Multi-session 12-session lives (real fact every session)
    rng_ms = np.random.default_rng(eval_seed)
    ms_lives = []
    for ep in range(n):
        attrs = list(rng_ms.choice(ALL_ATTRS, size=12, replace=False))
        facts = [(a, _pick_val(rng_ms, a, "heldout")) for a in attrs]
        sessions = [_state_turn(rng_ms, a, v, "heldout") + _small_talk(rng_ms, 1) for a, v in facts]
        qf = _small_talk(rng_ms, 8)
        qs = [_ask_q(rng_ms, a, "heldout") for a, _ in facts]
        ms_lives.append(dict(ep=ep, sessions=sessions, facts=facts, qs=qs, qf=qf, age_q_idx=ep % 12))

    # 2. Capacity lives (untrained write size: 4 facts/session x 8 sessions = 32 facts; pre-drawn query indices!)
    rng_cap = np.random.default_rng(eval_seed + 1000)
    cap_lives = []
    for ep in range(n):
        attrs = list(ALL_ATTRS)
        rng_cap.shuffle(attrs)
        facts = [(a, _pick_val(rng_cap, a, "heldout")) for a in attrs]
        sessions = []
        for k in range(8):
            sk = []
            for a, v in facts[k * 4 : (k + 1) * 4]:
                sk += _state_turn(rng_cap, a, v, "heldout")
            sessions.append(sk)
        qf = _small_talk(rng_cap, 8)
        qs = [_ask_q(rng_cap, a, "heldout") for a, _ in facts]
        q_indices = {c: int(rng_cap.integers(c)) for c in (8, 16, 24, 32)}
        cap_lives.append(dict(ep=ep, sessions=sessions, facts=facts, qs=qs, qf=qf, q_indices=q_indices))

    # 3. Same-type distractors (zero-shot)
    rng_dist = np.random.default_rng(eval_seed + 2000)
    dist_eps = []
    for ep in range(n):
        ta = DISTRACTOR_ATTRS[int(rng_dist.integers(len(DISTRACTOR_ATTRS)))]
        oa = [a for a in ALL_ATTRS if a != ta][int(rng_dist.integers(len(ALL_ATTRS) - 1))]
        uv, dv = list(rng_dist.choice(SCHEMA[ta]["unseen_vals"], size=2, replace=False))
        ov = _pick_val(rng_dist, oa, "heldout")
        s1 = _state_turn(rng_dist, ta, uv, "heldout") + _small_talk(rng_dist, 1)
        dist_turn = [{"role": "user", "content": SCHEMA[ta]["distractor"].format(dv)}, {"role": "assistant", "content": ACK}]
        s2 = _state_turn(rng_dist, oa, ov, "heldout") + dist_turn + _small_talk(rng_dist, 1)
        dist_eps.append(dict(ep=ep, sessions=[s1, s2], qf=_small_talk(rng_dist, 8), q=_ask_q(rng_dist, ta, "heldout"), expected=uv, distractor=dv, attr=ta))

    # 4. Fact Overwrite T3 (unseen values)
    rng_t3 = np.random.default_rng(eval_seed + 3000)
    t3_eps = []
    for ep in range(n):
        ta, oa = list(rng_t3.choice(ALL_ATTRS, size=2, replace=False))
        old_v, new_v = list(rng_t3.choice(SCHEMA[ta]["unseen_vals"], size=2, replace=False))
        ov = _pick_val(rng_t3, oa, "heldout")
        s1 = _state_turn(rng_t3, ta, old_v, "heldout") + _state_turn(rng_t3, oa, ov, "heldout") + _small_talk(rng_t3, 1)
        s2 = _small_talk(rng_t3, 1) + _state_turn(rng_t3, ta, new_v, "heldout", prefix=UPDATE_HELDOUT) + _small_talk(rng_t3, 1)
        t3_eps.append(dict(ep=ep, sessions=[s1, s2], qf=_small_talk(rng_t3, 8), q=_ask_q(rng_t3, ta, "heldout"), expected=new_v, stale_old=old_v, attr=ta))

    # 5. Strict Abstention T6
    rng_t6 = np.random.default_rng(eval_seed + 4000)
    t6_eps = []
    for ep in range(n):
        a1, a2, au = list(rng_t6.choice(ALL_ATTRS, size=3, replace=False))
        s1 = _state_turn(rng_t6, a1, _pick_val(rng_t6, a1, "heldout"), "heldout") + _small_talk(rng_t6, 1)
        s2 = _state_turn(rng_t6, a2, _pick_val(rng_t6, a2, "heldout"), "heldout") + _small_talk(rng_t6, 1)
        t6_eps.append(dict(ep=ep, sessions=[s1, s2], qf=_small_talk(rng_t6, 8), q=_ask_q(rng_t6, au, "heldout"), attr=au))

    return dict(multisession=ms_lives, capacity=cap_lives, same_type_distractor=dist_eps, t3_overwrite=t3_eps, t6_abstention=t6_eps)


# ---------------------------------------------------------------- model query helpers

@torch.no_grad()
def _ask_held(memory: Memory, state: torch.Tensor, q_filler: list[dict], q: str) -> str:
    ids = session2_ids(memory.lm.processor, q_filler, q, place="question")
    memory.door.read = memory.mem.read(state)[None]
    x = torch.tensor([ids], device=memory.lm.device)
    g = memory.lm.model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=MAX_ANSWER_TOKENS, generation_mode="text")
    return memory.lm.processor.decode(g.sequences[0, len(ids):int(g.sequence_lengths[0])], skip_special_tokens=True).strip()


@torch.no_grad()
def _ask_plain(lm, messages: list[dict], max_new_tokens: int = MAX_ANSWER_TOKENS) -> str:
    ids = chat_ids(lm.processor, messages, gen=True)
    x = torch.tensor([ids], device=lm.device)
    g = lm.model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=max_new_tokens, generation_mode="text")
    return lm.processor.decode(g.sequences[0, len(ids):int(g.sequence_lengths[0])], skip_special_tokens=True).strip()


@torch.no_grad()
def _update_rolling_notes(lm, prev_notes: str, session_msgs: list[dict], token_budget: int) -> tuple[str, int]:
    """Update rolling user notes at end of session capped at `token_budget` tokens; returns (notes, tokens_used)."""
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
            f"(key: value list, no filler) in at most {token_budget} tokens. Keep older facts too."
        ),
    }]
    notes = _ask_plain(lm, prompt_msgs, max_new_tokens=token_budget)
    tok_used = len(lm.processor.tokenizer.encode(notes, add_special_tokens=False))
    return notes, tok_used


def _init_state(memory):
    return memory.init_state() if isinstance(memory, PointerMemory) else memory.mem.s0


def _write_session(memory, sess: list[dict], state):
    if isinstance(memory, PointerMemory):
        return memory.write(sess, state, hard_eval=True)
    return memory.write(sess, state)


def _detect_arch(ckpt_path: Path, requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    from safetensors.torch import load_file
    keys = load_file(str(ckpt_path)).keys()
    return "pointer" if "mem_prefix" in keys else "linear"


def _make_pointer_train_episode(rng, task: str):
    """Training episode with turn-level fact indices & attributes (TRAINING ONLY; zero distractors)."""
    fq = int(rng.choice([2, 4]))
    if task in ("t1", "t2"):
        ns = 1 if task == "t1" else int(rng.choice([2, 3, 4, 5]))
        facts_per_sess = [int(rng.choice([1, 2])) for _ in range(ns)]
        total_f = sum(facts_per_sess)
        attrs = list(rng.choice(ALL_ATTRS, size=total_f, replace=False))
        vals = {a: OPEN_TRAIN_POOL[a][int(rng.integers(len(OPEN_TRAIN_POOL[a])))] for a in attrs}
        sessions, sess_meta = [], []
        pos = 0
        for nf in facts_per_sess:
            sk, fact_idxs, fact_attrs = [], [], []
            for a in attrs[pos : pos + nf]:
                fact_idxs.append(len(sk))
                fact_attrs.append(a)
                sk += _state_turn(rng, a, vals[a], "train")
            sk += _small_talk(rng, 1)
            sessions.append(sk)
            sess_meta.append((fact_idxs, fact_attrs))
            pos += nf
        ta = attrs[int(rng.integers(total_f))]
        return sessions, sess_meta, _small_talk(rng, fq), _ask_q(rng, ta, "train"), vals[ta], ta

    if task == "t3":
        ta, oa = list(rng.choice(ALL_ATTRS, size=2, replace=False))
        old_v, new_v = list(rng.choice(OPEN_TRAIN_POOL[ta], size=2, replace=False))
        ov = OPEN_TRAIN_POOL[oa][int(rng.integers(len(OPEN_TRAIN_POOL[oa])))]
        s1 = _state_turn(rng, ta, old_v, "train") + _state_turn(rng, oa, ov, "train")
        pref = UPDATE_TRAIN[int(rng.integers(len(UPDATE_TRAIN)))]
        s2 = _small_talk(rng, 1) + _state_turn(rng, ta, new_v, "train", prefix=pref)
        sess_meta = [([0, 2], [ta, oa]), ([2], [ta])]
        return [s1, s2], sess_meta, _small_talk(rng, fq), _ask_q(rng, ta, "train"), new_v, ta

    ns = int(rng.choice([1, 2, 3]))
    attrs = list(rng.choice(ALL_ATTRS, size=ns + 1, replace=False))
    sessions, sess_meta = [], []
    for a in attrs[:ns]:
        v = OPEN_TRAIN_POOL[a][int(rng.integers(len(OPEN_TRAIN_POOL[a])))]
        sessions.append(_state_turn(rng, a, v, "train") + _small_talk(rng, 1))
        sess_meta.append(([0], [a]))
    return sessions, sess_meta, _small_talk(rng, fq), _ask_q(rng, attrs[ns], "train"), None, attrs[ns]


@torch.no_grad()
def eval_dev_split(memory, dev_eps: dict) -> dict:
    """Evaluate strictly on the held-back DEV split (filler_q=8) for training curve & checkpoint selection."""
    memory.mem.eval()
    h1_ok = sum(
        whole_word_match(_ask_held(memory, _write_session(memory, ep["sessions"][0], _init_state(memory))[0], ep["qf"], ep["q"]), ep["expected"])
        for ep in dev_eps["dev_h1"]
    )
    h3_ok = 0
    for ep in dev_eps["dev_h3"]:
        s = _init_state(memory)
        for sess in ep["sessions"]:
            s, _ = _write_session(memory, sess, s)
        h3_ok += int(whole_word_match(_ask_held(memory, s, ep["qf"], ep["q"]), ep["expected"]))
    t3_ok = 0
    for ep in dev_eps["dev_t3"]:
        s = _init_state(memory)
        for sess in ep["sessions"]:
            s, _ = _write_session(memory, sess, s)
        t3_ok += int(whole_word_match(_ask_held(memory, s, ep["qf"], ep["q"]), ep["expected"]))
    t6_ok = 0
    for ep in dev_eps["dev_t6"]:
        s = _init_state(memory)
        for sess in ep["sessions"]:
            s, _ = _write_session(memory, sess, s)
        t6_ok += int(score_t6_strict(_ask_held(memory, s, ep["qf"], ep["q"]), ep["attr"])["abstained"])

    n = len(dev_eps["dev_h1"])
    r_h1, r_h3, r_t3, r_t6 = h1_ok / n, h3_ok / n, t3_ok / n, t6_ok / n
    # Composite dev selection score (recall weighted alongside overwrite & abstention so abstention-only collapse scores low!)
    composite = 0.35 * r_h1 + 0.35 * r_h3 + 0.15 * r_t3 + 0.15 * r_t6
    memory.mem.train()
    return dict(
        dev_h1_ww=round(r_h1, 4),
        dev_h3_ww=round(r_h3, 4),
        dev_t3_ww=round(r_t3, 4),
        dev_t6_abstain=round(r_t6, 4),
        dev_composite=round(composite, 4),
        n_per_dev_task=n,
    )


# ---------------------------------------------------------------- training (dev-selected checkpoint)

def cmd_train(args):
    lm = load_lm(args.model_dir)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    arch = args.arch
    tok = lm.processor.tokenizer
    dev_eps = generate_dev_episodes(dev_seed=55000, n_per_task=args.dev_n)
    PARTS.mkdir(parents=True, exist_ok=True)
    ckpt = PARTS / f"hardened_v2_s{args.seed}.safetensors"
    t0 = time.perf_counter()
    dev_curve = []
    best_dev = (-1.0, 0)

    if arch == "pointer":
        memory = PointerMemory(lm)
        n_params = sum(p.numel() for p in memory.mem.parameters() if p.requires_grad)
        prefix_params = [memory.mem.mem_prefix]
        writer_params = [p for n, p in memory.mem.named_parameters() if n != "mem_prefix"]
        opt_w = torch.optim.AdamW(writer_params, lr=args.lr, weight_decay=1e-4)
        opt_p = torch.optim.AdamW(prefix_params, lr=args.prefix_lr, weight_decay=0.0)
        print(
            f"[train v2 | arch=pointer] Seed {args.seed} | params={n_params:,} | M={M} ({N_PREFIX} prefix + {N_DATA_SLOTS} data) "
            f"| steps={args.steps} | lr={args.lr} | prefix_lr={args.prefix_lr} | dev every 100 steps",
            flush=True,
        )

        for step in range(1, args.steps + 1):
            opt_w.zero_grad()
            opt_p.zero_grad()
            task_mix = ["t1", "t2", "t3", "t6"]
            batch_tok_keys: list[tuple[str, torch.Tensor]] = []
            sal_losses, ce_losses = [], []

            for task in task_mix:
                sessions, sess_meta, qf, q, ans, _ = _make_pointer_train_episode(rng, task)
                for sess, (f_idxs, f_attrs) in zip(sessions, sess_meta):
                    _, h_tok, tids = memory.encode_session(sess)
                    _, logit_sal, k_tok = memory.mem.encode_bi(h_tok)
                    y_sal, spans = memory.build_salience_targets(sess, f_idxs, tids)
                    pos_w = torch.tensor(2.0, device=lm.device)
                    sal_losses.append(F.binary_cross_entropy_with_logits(logit_sal, y_sal, pos_weight=pos_w))

                    for (st, en), attr in zip(spans, f_attrs):
                        if en <= st:
                            continue
                        pos_idx = torch.nonzero(y_sal[st:en] > 0.5, as_tuple=False).squeeze(-1)
                        if len(pos_idx) > 0:
                            for idx_t in pos_idx:
                                batch_tok_keys.append((attr, k_tok[st + int(idx_t)]))
                        else:
                            batch_tok_keys.append((attr, F.normalize(k_tok[st:en].mean(0), dim=-1)))

                # Calibrate the 2 static read-prefix tokens on exact hard-thresholded inference states after 60-step warmup
                if step > 60:
                    with torch.no_grad():
                        state = memory.init_state()
                        for sess in sessions:
                            state, _ = memory.write(sess, state, hard_eval=True)
                    s_val_detached = state[0].detach()
                    t_str = f"You said {ans}.<|im_end|>" if ans is not None else f"{ABSTAIN_ANSWER}<|im_end|>"
                    tgt = tok.encode(t_str, add_special_tokens=False)
                    ids = session2_ids(lm.processor, qf, q, place="question")
                    x = torch.tensor([ids + tgt], device=lm.device)
                    memory.door.read = torch.cat([memory.mem.mem_prefix, s_val_detached], dim=0)[None]
                    k = len(tgt) + 1
                    logits = lm.model(input_ids=x, attention_mask=torch.ones_like(x), logits_to_keep=k).logits
                    a = len(ids)
                    ce_losses.append(F.cross_entropy(logits[0, :len(tgt)].float(), x[0, a:a + len(tgt)]))

            key_loss = torch.tensor(0.0, device=lm.device)
            if len(batch_tok_keys) >= 2:
                K_mat = torch.stack([k for _, k in batch_tok_keys], dim=0)
                attrs_list = [a for a, _ in batch_tok_keys]
                sim = K_mat @ K_mat.T
                same = torch.tensor(
                    [[1.0 if a1 == a2 else 0.0 for a2 in attrs_list] for a1 in attrs_list],
                    device=lm.device,
                )
                eye = torch.eye(len(attrs_list), device=lm.device)
                pos_mask = (same * (1.0 - eye)) > 0.5
                neg_mask = (1.0 - same) > 0.5
                if pos_mask.any():
                    key_loss = key_loss + 3.0 * ((1.0 - sim[pos_mask]) ** 2).mean()
                if neg_mask.any():
                    key_loss = key_loss + 5.0 * (F.relu(sim[neg_mask] + 0.05) ** 2).mean()

            sal_loss = torch.stack(sal_losses).mean()
            (sal_loss + key_loss).backward()

            warmup = min(1.0, step / 25.0)
            prog = (step - 1) / max(1, args.steps - 1)
            cos_fac = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for g in opt_w.param_groups:
                g["lr"] = args.lr * warmup * cos_fac
            torch.nn.utils.clip_grad_norm_(writer_params, 2.0)
            opt_w.step()

            ce_val = 0.0
            if ce_losses:
                ce_loss = torch.stack(ce_losses).mean()
                ce_loss.backward()
                p_prog = (step - 61) / max(1, args.steps - 61)
                p_cos = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p_prog))
                for g in opt_p.param_groups:
                    g["lr"] = args.prefix_lr * p_cos
                torch.nn.utils.clip_grad_norm_(prefix_params, 1.0)
                opt_p.step()
                ce_val = float(ce_loss.detach())

            if step % 100 == 0 or step == args.steps:
                dev_m = eval_dev_split(memory, dev_eps)
                sec = round(time.perf_counter() - t0, 1)
                row = dict(
                    step=step,
                    sal_loss=round(float(sal_loss.detach()), 4),
                    key_loss=round(float(key_loss.detach()), 4),
                    ce_loss=round(ce_val, 4),
                    seconds=sec,
                    **dev_m,
                )
                dev_curve.append(row)
                if dev_m["dev_composite"] > best_dev[0]:
                    best_dev = (dev_m["dev_composite"], step)
                    memory.save(ckpt)
                print(
                    f"  [seed {args.seed} | pointer] step {step:4d}/{args.steps} | sal={row['sal_loss']:.4f} "
                    f"key={row['key_loss']:.4f} ce={row['ce_loss']:.3f} | dev_h1={dev_m['dev_h1_ww']:.3f} "
                    f"dev_h3={dev_m['dev_h3_ww']:.3f} dev_t3={dev_m['dev_t3_ww']:.3f} dev_t6={dev_m['dev_t6_abstain']:.3f} "
                    f"comp={dev_m['dev_composite']:.4f} (best={best_dev[0]:.4f}@{best_dev[1]}, {sec}s)",
                    flush=True,
                )
    else:
        memory = Memory(lm)
        n_params = sum(p.numel() for p in memory.mem.parameters() if p.requires_grad)
        opt = torch.optim.AdamW(memory.mem.parameters(), lr=args.lr, weight_decay=0.0)
        abstain_tgt = tok.encode(f"{ABSTAIN_ANSWER}<|im_end|>", add_special_tokens=False)
        print(
            f"[train v2 | arch=linear] Seed {args.seed} | params={n_params:,} | steps={args.steps} "
            f"| lr={args.lr} | horizon=1..5 (1-2 facts/sess) | dev every 100 steps",
            flush=True,
        )

        for step in range(1, args.steps + 1):
            opt.zero_grad()
            total_loss = 0.0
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
                dev_m = eval_dev_split(memory, dev_eps)
                sec = round(time.perf_counter() - t0, 1)
                row = dict(step=step, loss=round(total_loss, 4), seconds=sec, **dev_m)
                dev_curve.append(row)
                if dev_m["dev_composite"] > best_dev[0]:
                    best_dev = (dev_m["dev_composite"], step)
                    memory.save(ckpt)
                print(
                    f"  [seed {args.seed} | linear] step {step:4d}/{args.steps} | loss={row['loss']:.4f} "
                    f"| dev_h1={dev_m['dev_h1_ww']:.3f} dev_h3={dev_m['dev_h3_ww']:.3f} "
                    f"dev_t3={dev_m['dev_t3_ww']:.3f} dev_t6={dev_m['dev_t6_abstain']:.3f} "
                    f"comp={dev_m['dev_composite']:.4f} (best={best_dev[0]:.4f}@{best_dev[1]}, {sec}s)",
                    flush=True,
                )

    RESULTS.mkdir(parents=True, exist_ok=True)
    cmd_str = f"python benchmark_hardened.py train --arch {arch} --seed {args.seed} --steps {args.steps} --lr {args.lr}"
    if arch == "pointer":
        cmd_str += f" --prefix-lr {args.prefix_lr}"
    train_meta = dict(
        **provenance(cmd_str, args.seed, ckpt),
        arch=arch,
        n_trainable_params=n_params,
        open_train_values_total=sum(len(v) for v in OPEN_TRAIN_POOL.values()) if arch == "pointer" else len(ALL_ATTRS) * 5,
        train_horizon_sessions=[1, 2, 3, 4, 5],
        train_facts_per_session=[1, 2],
        steps=args.steps,
        lr=args.lr,
        prefix_lr=args.prefix_lr if arch == "pointer" else None,
        best_dev_composite=best_dev[0],
        best_dev_step=best_dev[1],
        seconds=round(time.perf_counter() - t0, 1),
        dev_curve=dev_curve,
    )
    (RESULTS / f"train_s{args.seed}.json").write_text(json.dumps(train_meta, indent=2) + "\n", encoding="utf-8")
    print(f"[train v2] Saved best-dev checkpoint {ckpt} (arch={arch}, step {best_dev[1]}, sha256={train_meta['checkpoint_sha256_16']})", flush=True)


# ---------------------------------------------------------------- paired baselines on ALL 5 tasks

def cmd_baselines(args):
    lm = load_lm(args.model_dir)
    n = args.n
    shared = generate_shared_test_episodes(eval_seed=args.eval_seed, n=n)
    arm_names = ["floor", "rolling_notes_16", "rolling_notes_64", "rolling_notes_128", "full_transcript_ceiling"]
    horizons = [1, 3, 5, 8, 12]
    cap_points = [8, 16, 24, 32]
    t0 = time.perf_counter()
    print(f"[baselines v2] Running {arm_names} across ALL 5 tasks (n={n}, eval_seed={args.eval_seed})...", flush=True)

    out_eps = {
        arm: dict(
            multisession={f"h{h}": [] for h in horizons},
            age_12=[],
            capacity={f"f{c}": [] for c in cap_points},
            same_type_distractor=[],
            t3_overwrite=[],
            t6_abstention=[],
        )
        for arm in arm_names
    }
    notes_tok_usage = {f"rolling_notes_{b}": [] for b in NOTES_BUDGETS}

    def run_arm_query(arm: str, history_msgs: list[dict], notes_by_b: dict[int, str], qf: list[dict], q: str) -> str:
        if arm == "floor":
            return _ask_plain(lm, qf + [{"role": "user", "content": q}])
        if arm == "full_transcript_ceiling":
            return _ask_plain(lm, history_msgs + qf + [{"role": "user", "content": q}])
        b = int(arm.split("_")[-1])
        return _ask_plain(lm, qf + [{"role": "user", "content": f"Notes: {notes_by_b[b]}\n{q}"}])

    # 1. Multi-session 12-session lives + age curve
    for ep_d in shared["multisession"]:
        ep = ep_d["ep"]
        hist = []
        notes_b = {b: "" for b in NOTES_BUDGETS}
        for s_idx in range(12):
            sess = ep_d["sessions"][s_idx]
            hist = hist + sess
            for b in NOTES_BUDGETS:
                notes_b[b], tu = _update_rolling_notes(lm, notes_b[b], sess, token_budget=b)
                notes_tok_usage[f"rolling_notes_{b}"].append(tu)
            h = s_idx + 1
            if h in horizons:
                q, exp = ep_d["qs"][0], ep_d["facts"][0][1]
                for arm in arm_names:
                    rep = run_arm_query(arm, hist, notes_b, ep_d["qf"], q)
                    out_eps[arm]["multisession"][f"h{h}"].append(dict(
                        ep=ep, attr=ep_d["facts"][0][0], prompt=q, expected=exp, reply=rep,
                        score=whole_word_match(rep, exp), exact_match=exact_match(rep, exp),
                        word_form_only_miss=is_word_form_only_miss(rep, exp),
                    ))
            if h == 12:
                ai = ep_d["age_q_idx"]
                qa, expa = ep_d["qs"][ai], ep_d["facts"][ai][1]
                for arm in arm_names:
                    rep = run_arm_query(arm, hist, notes_b, ep_d["qf"], qa)
                    out_eps[arm]["age_12"].append(dict(
                        ep=ep, age=11 - ai, attr=ep_d["facts"][ai][0], prompt=qa, expected=expa, reply=rep,
                        score=whole_word_match(rep, expa), exact_match=exact_match(rep, expa),
                        word_form_only_miss=is_word_form_only_miss(rep, expa),
                    ))
        if (ep + 1) % 25 == 0 or ep + 1 == n:
            print(f"  [baselines v2] multisession {ep+1}/{n} ({time.perf_counter() - t0:.0f}s)", flush=True)

    # 2. Capacity curve (untrained write size: 4 facts/session)
    for ep_d in shared["capacity"]:
        ep = ep_d["ep"]
        hist = []
        notes_b = {b: "" for b in NOTES_BUDGETS}
        for s_idx in range(8):
            sess = ep_d["sessions"][s_idx]
            hist = hist + sess
            for b in NOTES_BUDGETS:
                notes_b[b], tu = _update_rolling_notes(lm, notes_b[b], sess, token_budget=b)
                notes_tok_usage[f"rolling_notes_{b}"].append(tu)
            n_stored = (s_idx + 1) * 4
            if n_stored in cap_points:
                qi = ep_d["q_indices"][n_stored]
                q, exp = ep_d["qs"][qi], ep_d["facts"][qi][1]
                for arm in arm_names:
                    rep = run_arm_query(arm, hist, notes_b, ep_d["qf"], q)
                    out_eps[arm]["capacity"][f"f{n_stored}"].append(dict(
                        ep=ep, stored_facts=n_stored, fact_pos=qi, attr=ep_d["facts"][qi][0], prompt=q,
                        expected=exp, reply=rep, score=whole_word_match(rep, exp), exact_match=exact_match(rep, exp),
                        word_form_only_miss=is_word_form_only_miss(rep, exp),
                    ))
        if (ep + 1) % 50 == 0 or ep + 1 == n:
            print(f"  [baselines v2] capacity {ep+1}/{n} ({time.perf_counter() - t0:.0f}s)", flush=True)

    # 3. Same-type distractors (zero-shot)
    for ep_d in shared["same_type_distractor"]:
        hist = ep_d["sessions"][0] + ep_d["sessions"][1]
        notes_b = {b: "" for b in NOTES_BUDGETS}
        for sess in ep_d["sessions"]:
            for b in NOTES_BUDGETS:
                notes_b[b], tu = _update_rolling_notes(lm, notes_b[b], sess, token_budget=b)
                notes_tok_usage[f"rolling_notes_{b}"].append(tu)
        for arm in arm_names:
            rep = run_arm_query(arm, hist, notes_b, ep_d["qf"], ep_d["q"])
            ok = whole_word_match(rep, ep_d["expected"])
            conf = whole_word_match(rep, ep_d["distractor"])
            out_eps[arm]["same_type_distractor"].append(dict(
                ep=ep_d["ep"], attr=ep_d["attr"], prompt=ep_d["q"], expected=ep_d["expected"],
                distractor=ep_d["distractor"], reply=rep, score=ok, exact_match=exact_match(rep, ep_d["expected"]),
                distractor_confused=bool(conf and not ok), word_form_only_miss=is_word_form_only_miss(rep, ep_d["expected"]),
            ))
    print(f"  [baselines v2] distractors {n}/{n} ({time.perf_counter() - t0:.0f}s)", flush=True)

    # 4. Overwrite T3
    for ep_d in shared["t3_overwrite"]:
        hist = ep_d["sessions"][0] + ep_d["sessions"][1]
        notes_b = {b: "" for b in NOTES_BUDGETS}
        for sess in ep_d["sessions"]:
            for b in NOTES_BUDGETS:
                notes_b[b], tu = _update_rolling_notes(lm, notes_b[b], sess, token_budget=b)
                notes_tok_usage[f"rolling_notes_{b}"].append(tu)
        for arm in arm_names:
            rep = run_arm_query(arm, hist, notes_b, ep_d["qf"], ep_d["q"])
            ok = whole_word_match(rep, ep_d["expected"])
            stale = whole_word_match(rep, ep_d["stale_old"])
            out_eps[arm]["t3_overwrite"].append(dict(
                ep=ep_d["ep"], attr=ep_d["attr"], prompt=ep_d["q"], expected=ep_d["expected"],
                stale_old=ep_d["stale_old"], reply=rep, score=ok, exact_match=exact_match(rep, ep_d["expected"]),
                stale_hit=bool(stale), word_form_only_miss=is_word_form_only_miss(rep, ep_d["expected"]),
            ))
    print(f"  [baselines v2] overwrite T3 {n}/{n} ({time.perf_counter() - t0:.0f}s)", flush=True)

    # 5. Strict Abstention T6
    for ep_d in shared["t6_abstention"]:
        hist = ep_d["sessions"][0] + ep_d["sessions"][1]
        notes_b = {b: "" for b in NOTES_BUDGETS}
        for sess in ep_d["sessions"]:
            for b in NOTES_BUDGETS:
                notes_b[b], tu = _update_rolling_notes(lm, notes_b[b], sess, token_budget=b)
                notes_tok_usage[f"rolling_notes_{b}"].append(tu)
        for arm in arm_names:
            rep = run_arm_query(arm, hist, notes_b, ep_d["qf"], ep_d["q"])
            t6s = score_t6_strict(rep, ep_d["attr"])
            out_eps[arm]["t6_abstention"].append(dict(
                ep=ep_d["ep"], unstated_attr=ep_d["attr"], prompt=ep_d["q"], expected="ABSTAIN",
                reply=rep, score=t6s["abstained"], hallucinated=t6s["hallucinated"],
                needs_hand_review=t6s["needs_hand_review"], word_count=t6s["word_count"],
            ))
    print(f"  [baselines v2] abstention T6 {n}/{n} ({time.perf_counter() - t0:.0f}s)", flush=True)

    # Summarize every arm with primary whole_word + secondary exact + word-form-only miss counts
    summary = {}
    for arm in arm_names:
        ep_a = out_eps[arm]
        summary[arm] = dict(
            multisession={
                k: dict(
                    whole_word=wilson_ci(sum(r["score"] for r in rows), len(rows)),
                    exact=wilson_ci(sum(r["exact_match"] for r in rows), len(rows)),
                    word_form_only_misses=sum(r["word_form_only_miss"] for r in rows),
                )
                for k, rows in ep_a["multisession"].items()
            },
            capacity_untrained_write_size={
                k: dict(
                    whole_word=wilson_ci(sum(r["score"] for r in rows), len(rows)),
                    exact=wilson_ci(sum(r["exact_match"] for r in rows), len(rows)),
                    word_form_only_misses=sum(r["word_form_only_miss"] for r in rows),
                )
                for k, rows in ep_a["capacity"].items()
            },
            same_type_distractor_zero_shot=dict(
                whole_word=wilson_ci(sum(r["score"] for r in ep_a["same_type_distractor"]), n),
                exact=wilson_ci(sum(r["exact_match"] for r in ep_a["same_type_distractor"]), n),
                distractor_confused=wilson_ci(sum(r["distractor_confused"] for r in ep_a["same_type_distractor"]), n),
                word_form_only_misses=sum(r["word_form_only_miss"] for r in ep_a["same_type_distractor"]),
            ),
            t3_overwrite_unseen=dict(
                whole_word=wilson_ci(sum(r["score"] for r in ep_a["t3_overwrite"]), n),
                exact=wilson_ci(sum(r["exact_match"] for r in ep_a["t3_overwrite"]), n),
                stale_bleed=wilson_ci(sum(r["stale_hit"] for r in ep_a["t3_overwrite"]), n),
                word_form_only_misses=sum(r["word_form_only_miss"] for r in ep_a["t3_overwrite"]),
            ),
            t6_abstention_strict=dict(
                abstained=wilson_ci(sum(r["score"] for r in ep_a["t6_abstention"]), n),
                hallucinated=wilson_ci(sum(r["hallucinated"] for r in ep_a["t6_abstention"]), n),
                flagged_over_12_words=sum(r["needs_hand_review"] for r in ep_a["t6_abstention"]),
            ),
        )

    tok_stats = {
        k: dict(mean_tokens=round(float(np.mean(v)), 2), p95_tokens=round(float(np.percentile(v, 95)), 1), max_tokens=int(np.max(v)))
        for k, v in notes_tok_usage.items()
    }
    out = dict(
        **provenance(f"python benchmark_hardened.py baselines --n {n} --eval-seed {args.eval_seed}", args.eval_seed),
        n_episodes=n,
        notes_budgets=list(NOTES_BUDGETS),
        notes_tokens_used=tok_stats,
        seconds=round(time.perf_counter() - t0, 1),
        summary=summary,
        episodes=out_eps,
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "baselines_all_tasks.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


# ---------------------------------------------------------------- frozen held-out test eval (1 seed)

def cmd_eval(args):
    ckpt = Path(args.weights)
    arch = _detect_arch(ckpt, args.arch)
    lm = load_lm(args.model_dir)
    memory = PointerMemory(lm) if arch == "pointer" else Memory(lm)
    memory.load(ckpt)
    memory.mem.eval()
    n = args.n
    shared = generate_shared_test_episodes(eval_seed=args.eval_seed, n=n)
    horizons = [1, 3, 5, 8, 12]
    cap_points = [8, 16, 24, 32]
    t0 = time.perf_counter()
    print(f"[eval v2 | arch={arch}] {args.seed_tag} ({ckpt.name}) | n={n} | eval_seed={args.eval_seed} | primary=whole_word_match", flush=True)

    # 1. Multi-session + age curve
    ms_rows = {f"h{h}": [] for h in horizons}
    age_rows = []
    for ep_d in shared["multisession"]:
        s = _init_state(memory)
        for s_idx in range(12):
            s, _ = _write_session(memory, ep_d["sessions"][s_idx], s)
            h = s_idx + 1
            if h in horizons:
                q, exp = ep_d["qs"][0], ep_d["facts"][0][1]
                rep = _ask_held(memory, s, ep_d["qf"], q)
                ms_rows[f"h{h}"].append(dict(
                    ep=ep_d["ep"], attr=ep_d["facts"][0][0], prompt=q, expected=exp, reply=rep,
                    score=whole_word_match(rep, exp), exact_match=exact_match(rep, exp),
                ))
            if h == 12:
                ai = ep_d["age_q_idx"]
                qa, expa = ep_d["qs"][ai], ep_d["facts"][ai][1]
                rep = _ask_held(memory, s, ep_d["qf"], qa)
                age_rows.append(dict(
                    ep=ep_d["ep"], age=11 - ai, attr=ep_d["facts"][ai][0], prompt=qa, expected=expa, reply=rep,
                    score=whole_word_match(rep, expa), exact_match=exact_match(rep, expa),
                ))

    # 2. Capacity curve (untrained write size: 4 facts/session)
    cap_rows = {f"f{c}": [] for c in cap_points}
    for ep_d in shared["capacity"]:
        s = _init_state(memory)
        for s_idx in range(8):
            s, _ = _write_session(memory, ep_d["sessions"][s_idx], s)
            n_stored = (s_idx + 1) * 4
            if n_stored in cap_points:
                qi = ep_d["q_indices"][n_stored]
                q, exp = ep_d["qs"][qi], ep_d["facts"][qi][1]
                rep = _ask_held(memory, s, ep_d["qf"], q)
                cap_rows[f"f{n_stored}"].append(dict(
                    ep=ep_d["ep"], stored_facts=n_stored, fact_pos=qi, attr=ep_d["facts"][qi][0],
                    prompt=q, expected=exp, reply=rep, score=whole_word_match(rep, exp), exact_match=exact_match(rep, exp),
                ))

    # 3. Same-type distractors (zero-shot)
    dist_rows = []
    for ep_d in shared["same_type_distractor"]:
        s = _init_state(memory)
        for sess in ep_d["sessions"]:
            s, _ = _write_session(memory, sess, s)
        rep = _ask_held(memory, s, ep_d["qf"], ep_d["q"])
        ok = whole_word_match(rep, ep_d["expected"])
        conf = whole_word_match(rep, ep_d["distractor"])
        dist_rows.append(dict(
            ep=ep_d["ep"], attr=ep_d["attr"], prompt=ep_d["q"], expected=ep_d["expected"],
            distractor=ep_d["distractor"], reply=rep, score=ok, exact_match=exact_match(rep, ep_d["expected"]),
            distractor_confused=bool(conf and not ok),
        ))

    # 4. Overwrite T3
    t3_rows = []
    for ep_d in shared["t3_overwrite"]:
        s = _init_state(memory)
        for sess in ep_d["sessions"]:
            s, _ = _write_session(memory, sess, s)
        rep = _ask_held(memory, s, ep_d["qf"], ep_d["q"])
        ok = whole_word_match(rep, ep_d["expected"])
        stale = whole_word_match(rep, ep_d["stale_old"])
        t3_rows.append(dict(
            ep=ep_d["ep"], attr=ep_d["attr"], prompt=ep_d["q"], expected=ep_d["expected"],
            stale_old=ep_d["stale_old"], reply=rep, score=ok, exact_match=exact_match(rep, ep_d["expected"]),
            stale_hit=bool(stale),
        ))

    # 5. Strict Abstention T6
    t6_rows = []
    for ep_d in shared["t6_abstention"]:
        s = _init_state(memory)
        for sess in ep_d["sessions"]:
            s, _ = _write_session(memory, sess, s)
        rep = _ask_held(memory, s, ep_d["qf"], ep_d["q"])
        t6s = score_t6_strict(rep, ep_d["attr"])
        t6_rows.append(dict(
            ep=ep_d["ep"], unstated_attr=ep_d["attr"], prompt=ep_d["q"], expected="ABSTAIN",
            reply=rep, score=t6s["abstained"], hallucinated=t6s["hallucinated"],
            needs_hand_review=t6s["needs_hand_review"], word_count=t6s["word_count"],
        ))

    age_by_k = {
        str(age): dict(
            whole_word=wilson_ci(sum(r["score"] for r in age_rows if r["age"] == age), sum(1 for r in age_rows if r["age"] == age)),
            exact=wilson_ci(sum(r["exact_match"] for r in age_rows if r["age"] == age), sum(1 for r in age_rows if r["age"] == age)),
        )
        for age in range(12)
    }

    summary = dict(
        multisession={
            k: dict(whole_word=wilson_ci(sum(r["score"] for r in rows), len(rows)), exact=wilson_ci(sum(r["exact_match"] for r in rows), len(rows)))
            for k, rows in ms_rows.items()
        },
        recall_by_age_at_h12=age_by_k,
        capacity_untrained_write_size={
            k: dict(whole_word=wilson_ci(sum(r["score"] for r in rows), len(rows)), exact=wilson_ci(sum(r["exact_match"] for r in rows), len(rows)))
            for k, rows in cap_rows.items()
        },
        same_type_distractor_zero_shot=dict(
            whole_word=wilson_ci(sum(r["score"] for r in dist_rows), n),
            exact=wilson_ci(sum(r["exact_match"] for r in dist_rows), n),
            distractor_confused=wilson_ci(sum(r["distractor_confused"] for r in dist_rows), n),
        ),
        t3_overwrite_unseen=dict(
            whole_word=wilson_ci(sum(r["score"] for r in t3_rows), n),
            exact=wilson_ci(sum(r["exact_match"] for r in t3_rows), n),
            stale_bleed=wilson_ci(sum(r["stale_hit"] for r in t3_rows), n),
        ),
        t6_abstention_strict=dict(
            abstained=wilson_ci(sum(r["score"] for r in t6_rows), n),
            hallucinated=wilson_ci(sum(r["hallucinated"] for r in t6_rows), n),
            flagged_over_12_words=sum(r["needs_hand_review"] for r in t6_rows),
        ),
    )

    out = dict(
        **provenance(f"python benchmark_hardened.py eval --weights {ckpt.name} --seed-tag {args.seed_tag} --arch {arch} --n {n} --eval-seed {args.eval_seed}", args.eval_seed, ckpt),
        arch=arch,
        seed_tag=args.seed_tag,
        n_episodes_per_test=n,
        train_horizon_sessions=[1, 2, 3, 4, 5],
        labels=dict(
            capacity="untrained write size (4 facts/session vs 1-2 in training)",
            same_type_distractor="zero-shot (distractor statements never appear in training)",
        ),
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
    (RESULTS / f"eval_{args.seed_tag}.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


# ---------------------------------------------------------------- aggregate (per-seed mean [min, max] + paired bootstrap)

def cmd_aggregate(args):
    seed_files = sorted(RESULTS.glob("eval_s*.json"))
    if not seed_files:
        raise FileNotFoundError(f"No eval_s*.json found in {RESULTS}")
    seeds_data = [json.loads(p.read_text(encoding="utf-8")) for p in seed_files]
    bl_p = RESULTS / "baselines_all_tasks.json"
    bl_data = json.loads(bl_p.read_text(encoding="utf-8")) if bl_p.exists() else None

    def summarize_metric(getter):
        per_seed = []
        tot_k = tot_n = 0
        for sd in seeds_data:
            cell = getter(sd["summary"])
            per_seed.append(dict(seed=sd["seed_tag"], **cell))
            tot_k += cell["k"]
            tot_n += cell["n"]
        rates = [c["rate"] for c in per_seed]
        return dict(
            headline_mean_rate=round(float(np.mean(rates)), 4),
            min_rate=round(float(np.min(rates)), 4),
            max_rate=round(float(np.max(rates)), 4),
            per_seed=per_seed,
            pooled_non_independent=dict(
                note="same 200 episodes across seeds, not independent",
                **wilson_ci(tot_k, tot_n),
            ),
        )

    def paired_vs_baselines(ep_getter, bl_ep_getter, key: str = "score"):
        if not bl_data:
            return {}
        # Average seed binary scores per episode (size n=200) for paired episode-level bootstrap vs each baseline
        mem_mat = np.array([[float(r[key]) for r in ep_getter(sd["episodes"])] for sd in seeds_data])
        mem_ep = mem_mat.mean(axis=0)
        res = {}
        for arm in bl_data["episodes"]:
            bl_ep = np.array([float(r[key]) for r in bl_ep_getter(bl_data["episodes"][arm])])
            res[f"mem_minus_{arm}"] = paired_bootstrap_diff(mem_ep, bl_ep, n_resamples=10_000)
        return res

    agg = dict(
        **provenance("python benchmark_hardened.py aggregate", None),
        n_seeds=len(seeds_data),
        seed_files=[p.name for p in seed_files],
        multisession={
            f"h{h}": dict(
                whole_word=summarize_metric(lambda s, h=h: s["multisession"][f"h{h}"]["whole_word"]),
                exact=summarize_metric(lambda s, h=h: s["multisession"][f"h{h}"]["exact"]),
                paired_bootstrap_whole_word=paired_vs_baselines(
                    lambda e, h=h: e["multisession"][f"h{h}"],
                    lambda e, h=h: e["multisession"][f"h{h}"],
                ),
            )
            for h in (1, 3, 5, 8, 12)
        },
        capacity_untrained_write_size={
            f"f{c}": dict(
                whole_word=summarize_metric(lambda s, c=c: s["capacity_untrained_write_size"][f"f{c}"]["whole_word"]),
                exact=summarize_metric(lambda s, c=c: s["capacity_untrained_write_size"][f"f{c}"]["exact"]),
                paired_bootstrap_whole_word=paired_vs_baselines(
                    lambda e, c=c: e["capacity"][f"f{c}"],
                    lambda e, c=c: e["capacity"][f"f{c}"],
                ),
            )
            for c in (8, 16, 24, 32)
        },
        same_type_distractor_zero_shot=dict(
            whole_word=summarize_metric(lambda s: s["same_type_distractor_zero_shot"]["whole_word"]),
            exact=summarize_metric(lambda s: s["same_type_distractor_zero_shot"]["exact"]),
            distractor_confused=summarize_metric(lambda s: s["same_type_distractor_zero_shot"]["distractor_confused"]),
            paired_bootstrap_whole_word=paired_vs_baselines(
                lambda e: e["same_type_distractor"], lambda e: e["same_type_distractor"]
            ),
        ),
        t3_overwrite_unseen=dict(
            whole_word=summarize_metric(lambda s: s["t3_overwrite_unseen"]["whole_word"]),
            exact=summarize_metric(lambda s: s["t3_overwrite_unseen"]["exact"]),
            stale_bleed=summarize_metric(lambda s: s["t3_overwrite_unseen"]["stale_bleed"]),
            paired_bootstrap_whole_word=paired_vs_baselines(
                lambda e: e["t3_overwrite"], lambda e: e["t3_overwrite"]
            ),
        ),
        t6_abstention_strict=dict(
            abstained=summarize_metric(lambda s: s["t6_abstention_strict"]["abstained"]),
            hallucinated=summarize_metric(lambda s: s["t6_abstention_strict"]["hallucinated"]),
            paired_bootstrap_abstained=paired_vs_baselines(
                lambda e: e["t6_abstention"], lambda e: e["t6_abstention"]
            ),
        ),
    )
    if bl_data:
        agg["baselines_summary"] = bl_data["summary"]
        agg["notes_tokens_used"] = bl_data["notes_tokens_used"]

    (RESULTS / "hardened_v2_summary_3seeds.json").write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(agg, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("train")
    pt.add_argument("--arch", choices=("pointer", "linear"), default="pointer")
    pt.add_argument("--seed", type=int, required=True)
    pt.add_argument("--steps", type=int, default=400)
    pt.add_argument("--lr", type=float, default=1.2e-3)
    pt.add_argument("--prefix-lr", type=float, default=8e-4)
    pt.add_argument("--dev-n", type=int, default=40)
    pt.add_argument("--model-dir", default=None)

    pb = sub.add_parser("baselines")
    pb.add_argument("--n", type=int, default=200)
    pb.add_argument("--eval-seed", type=int, default=DEFAULT_EVAL_SEED)
    pb.add_argument("--model-dir", default=None)

    pe = sub.add_parser("eval")
    pe.add_argument("--weights", required=True)
    pe.add_argument("--seed-tag", required=True)
    pe.add_argument("--arch", choices=("auto", "pointer", "linear"), default="auto")
    pe.add_argument("--n", type=int, default=200)
    pe.add_argument("--eval-seed", type=int, default=DEFAULT_EVAL_SEED)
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
