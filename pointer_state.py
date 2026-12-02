"""Salience-Pointer Open-Vocabulary HeldState Memory (v2 architecture for Bosonoo/held-state-memory).

Keeps LFM3-Omni-2B 100% frozen, wipes conversation context completely between sessions, and carries
only a fixed-size continuous state tensor across sessions (M = 16 read tokens total):
  - mem_prefix: (2, d)   learned static read-prefix tokens (calibrates read/abstain without
                         closed-set memorization capacity; initialized from E["Notes:"])
  - S_val:      (14, d)  pure open-vocabulary token-manifold data slots (initialized to frozen E[" "])
  - S_key:      (14, 128) unit-norm semantic topic keys for in-place overwrite matching
  - S_occ:      (14,)    continuous slot occupancy in [0, 1]

At session end (`write`):
  1. Frozen LFM3 runs once over the session to produce layer-0 embeddings E and final hidden states H.
  2. A 1-layer bidirectional contextualizer computes per-token salience p_sal in (0, 1) and
     per-token semantic topic keys k_tok in S^{127}.
  3. Existing slots whose stored key matches an incoming salient token above `ov_thresh` are erased
     in place (and left-compacted at inference so multi-token updates land contiguously).
  4. Incoming salient tokens write into consecutive empty slots via a differentiable free-slot
     pointer:
         S_val_new = (1 - g) * S_val_erased + g * C_val.

At query time (`read`):
  Concatenates [mem_prefix, S_val] into M = 16 continuous memory tokens injected at [READ_ID * 16].
"""
from __future__ import annotations

import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from attach import language_model
from held_state import M, READ_ID, SYSTEM, chat_ids, session2_ids

N_PREFIX = 2
N_DATA_SLOTS = M - N_PREFIX  # 14 pure open-vocab data slots + 2 learned static prefix tokens = M=16

# Expanded TRAIN-ONLY open-vocabulary value pool (strictly filtered & asserted 0% overlap with
# dev_vals, unseen_vals, templates, small talk, ACK, SYSTEM, ABSTAIN, and UPDATE prefixes).
OPEN_TRAIN_EXTRA: dict[str, list[str]] = {
    "pet": [
        "Barnaby", "Chester", "Dottie", "Finn", "Gatsby", "Hazel", "Izzy", "Juno", "Kip", "Lola",
        "Mabel", "Noodle", "Oscar", "Poppy", "Quinn", "Rosie", "Scout", "Toby", "Vinnie", "Waffles",
        "Yogi", "Zelda", "Archie", "Baxter", "Clancy", "Dexter", "Elvis", "Frankie", "Gizmo", "Hugo",
    ],
    "town": [
        "Goulburn", "Maitland", "Grafton", "Lismore", "Bega", "Cooma", "Nowra", "Kiama", "Bowral", "Mudgee",
        "Parkes", "Forbes", "Cowra", "Young", "Yass", "Cootamundra", "Deniliquin", "Echuca", "Shepparton", "Wangaratta",
        "Wodonga", "Horsham", "Warrnambool", "Bairnsdale", "Sale", "Traralgon", "Bunbury", "Albany", "Geraldton", "Kalgoorlie",
    ],
    "job": [
        "carpenter", "mechanic", "pharmacist", "accountant", "veterinarian", "pilot", "librarian", "journalist", "painter", "tailor",
        "butcher", "barista", "paramedic", "firefighter", "geologist", "optometrist", "podiatrist", "surveyor", "locksmith", "glazier",
        "welder", "machinist", "blacksmith", "jeweller", "watchmaker", "upholsterer", "bookbinder", "auctioneer", "sommelier", "midwife",
    ],
    "colour": [
        "blue", "black", "white", "grey", "pink", "brown", "navy", "maroon", "gold", "silver",
        "cyan", "magenta", "turquoise", "lavender", "beige", "ivory", "coral", "ochre", "cerulean", "chartreuse",
        "burgundy", "lilac", "mauve", "cobalt", "emeraldine", "saffron", "vermilion", "sepia", "charcoal", "plum",
    ],
    "food": [
        "pizza", "ramen", "paella", "risotto", "burgers", "schnitzel", "moussaka", "biryani", "padthai", "pho",
        "pierogi", "empanadas", "arepas", "couscous", "shakshuka", "tagine", "goulash", "stroganoff", "carbonara", "ravioli",
        "enchiladas", "quesadilla", "burritos", "samosas", "pakora", "tempura", "teriyaki", "okonomiyaki", "gyoza", "laksa",
    ],
    "sister": [
        "Emma", "Olivia", "Ava", "Mia", "Amelia", "Isla", "Charlotte", "Harper", "Evelyn", "Abigail",
        "Emily", "Ella", "Scarlett", "Grace", "Chloeanne", "Victoria", "Riley", "Aria", "Lilyanne", "Aubrey",
        "Zoe", "Stella", "Natalie", "Leah", "Audrey", "Brooklyn", "Bella", "Claire", "Skylar", "Lucy",
    ],
    "car": [
        "Camry", "Swift", "Patrol", "Prado", "Jimny", "Civicx", "Impreza", "Lancer", "Accord", "Altima",
        "Sentra", "Elantra", "Sonata", "Tucson", "Sportage", "Sorento", "Cerato", "Qashqai", "Xtrail", "Navara",
        "Triton", "Pajero", "Kluger", "Fortuner", "Amarok", "Passat", "Polo", "Octavia", "Fabia", "Kodiaq",
    ],
    "hobby": [
        "baking", "cycling", "sailing", "knitting", "crochet", "woodworking", "calligraphy", "scrapbooking", "birding", "stargazing",
        "beekeeping", "foraging", "juggling", "whittling", "quilting", "embroidery", "macrame", "weaving", "sculpting", "printmaking",
        "sketching", "geocaching", "bouldering", "snorkelling", "freediving", "canoeing", "paddleboarding", "longboarding", "skateboarding", "rollerblading",
    ],
    "brother": [
        "Jack", "Oliver", "William", "James", "Henry", "Alexander", "Mason", "Michael", "Daniel", "Jacob",
        "Logan", "Jackson", "Levi", "Sebastian", "Samuel", "Benjamin", "Elijah", "Aiden", "Matthew", "Joseph",
        "Carter", "Wyatt", "Julian", "Grayson", "Leo", "Jayden", "Gabriel", "Lincoln", "Anthony", "Hudson",
    ],
    "mother": [
        "Patricia", "Jennifer", "Elizabeth", "Barbara", "Margaret", "Dorothy", "Sandra", "Ashley", "Kimberly", "Donna",
        "Michelle", "Emilyann", "Amanda", "Melissa", "Deborah", "Stephanie", "Rebecca", "Sharon", "Laura", "Cynthia",
        "Kathleen", "Amy", "Shirley", "Angela", "Brenda", "Pamela", "Nicole", "Samantha", "Katherine", "Christine",
    ],
    "father": [
        "Robert", "John", "Richard", "Thomas", "Charles", "Christopher", "Matthew", "Mark", "Donald", "Steven",
        "Paul", "Andrew", "Joshua", "Kenneth", "Kevin", "George", "Edward", "Ronald", "Timothy", "Jason",
        "Jeffrey", "Ryan", "Gary", "Nicholas", "Eric", "Stephen", "Larry", "Justin", "Scott", "Brandon",
    ],
    "cat_name": [
        "Smokey", "Tiger", "Oreo", "Bella", "Kitty", "Olivercat", "Leo", "Loki", "Charlie", "Misty",
        "Socks", "Patches", "Ginger", "Tigger", "Felix", "Garfield", "Salem", "Binx", "Casper", "Mochiroll",
        "Pumpkin", "Muffin", "Peanut", "Pickles", "Sprout", "Tofu", "Wafflescat", "Saffroncat", "Bramblecat", "Nutmeg",
    ],
    "birth_month": [
        "June", "October",
    ],
    "drink": [
        "water", "milk", "milkshake", "smoothie", "icedtea", "coconutwater", "kefir", "kvass", "ayran", "lassi",
        "sarsaparilla", "rootbeer", "creamsoda", "shandy", "spritzer", "cordial", "squashdrink", "barleywater", "hibiscustea", "limeade",
        "orangeade", "grapefruit", "cranberry", "pomegranate", "apricot", "guava", "lychee", "passionfruit", "tamarind", "elderflower",
    ],
    "sport": [
        "basketball", "baseball", "volleyball", "handball", "netball", "softball", "badminton", "tabletennis", "hockey", "icehockey",
        "lacrossex", "polo", "waterpolo", "wrestling", "judo", "karate", "taekwondo", "fencingx", "gymnastics", "athletics",
        "triathlon", "biathlon", "skiing", "snowboarding", "skating", "curlingx", "bowling", "snooker", "billiards", "darts",
    ],
    "instrument": [
        "guitar", "bass", "ukulele", "saxophone", "clarinet", "trombone", "tuba", "frenchhorn", "cornet", "bugle",
        "accordion", "harmonica", "bagpipes", "sitar", "tabla", "marimba", "xylophone", "vibraphone", "glockenspiel", "timpani",
        "congas", "bongos", "djembe", "cajon", "tambourine", "triangle", "harpsichord", "organ", "synthesizer", "theremin",
    ],
    "season": [
        "wet", "rainy", "snowy", "midwinter", "midsummer", "premonsoon", "postmonsoon", "lateautumn", "earlyspring", "indian",
        "frost", "blossom", "cicada", "stormy", "breezy", "sunnyseason", "coolseason", "warmseason", "foggy", "crisp",
    ],
    "country": [
        "France", "Germany", "Brazil", "Mexico", "Argentina", "Chile", "Colombia", "Sweden", "Finland", "Denmark",
        "Ireland", "Scotland", "Wales", "Belgium", "Netherlands", "Switzerland", "Austria", "Croatia", "Hungary", "Romania",
        "Bulgaria", "Vietnam", "Thailand", "Malaysia", "Indonesia", "Philippines", "Singapore", "Taiwan", "Mongolia", "Nepal",
    ],
    "language": [
        "Italian", "Portuguese", "Dutch", "Russian", "Ukrainian", "Czech", "Slovak", "Hungarian", "Romanian", "Greek",
        "Hebrew", "Persian", "Urdu", "Bengali", "Tamil", "Telugu", "Marathi", "Gujarati", "Punjabi", "Vietnamese",
        "Thai", "Indonesian", "Malay", "Tagalog", "Mandarin", "Cantonese", "Japanese", "Finnish", "Norwegian", "Danish",
    ],
    "flower": [
        "sunflower", "marigold", "petunia", "begonia", "geranium", "hydrangea", "azalea", "rhododendron", "magnolia", "gardenia",
        "hibiscusfl", "bougainvillea", "wisteria", "clematis", "foxglove", "snapdragon", "hollyhock", "delphinium", "lupin", "poppyfl",
        "anemone", "ranunculus", "buttercup", "bluebell", "snowdrop", "crocus", "hyacinth", "daffodil", "narcissus", "chrysanthemum",
    ],
    "tree": [
        "ash", "elm", "beech", "alder", "aspen", "poplar", "sycamore", "chestnut", "walnut", "hickory",
        "pecan", "hazelnut", "hawthorn", "rowan", "larch", "spruce", "hemlock", "fir", "yew", "juniper",
        "redwood", "eucalyptus", "acacia", "wattle", "banksia", "jacaranda", "fig", "olive", "citrus", "mulberry",
    ],
    "gemstone": [
        "diamond", "sapphire", "amethyst", "citrine", "aquamarine", "turquoise", "malachite", "lapis", "obsidian", "quartz",
        "agate", "jaspergem", "carnelian", "bloodstone", "moonstone", "sunstone", "labradorite", "fluorite", "spinel", "tourmaline",
        "tanzanite", "morganite", "kunzite", "alexandrite", "chrysoberyl", "rhodonite", "sodalite", "azurite", "pyrite", "hematite",
    ],
    "planet": [
        "Earth", "Titan", "Ganymede", "Callisto", "Io", "Enceladus", "Triton", "Charon", "Eris", "Haumea",
        "Makemake", "Sedna", "Vesta", "Pallas", "Junoplanet", "Hygiea", "Phobos", "Deimos", "Oberon", "Titania",
        "Miranda", "Ariel", "Umbriel", "Dione", "Rhea", "Iapetus", "Mimas", "Tethys", "Hyperion", "Kepler",
    ],
    "tea": [
        "assam", "ceylon", "earlgrey", "matchatea", "hojicha", "gyokuro", "bancha", "kukicha", "tieguanyin", "daohongpao",
        "lapsang", "keemun", "yunnan", "silverneedle", "whitepeony", "peppermint", "spearmint", "lemongrass", "verbena", "nettle",
        "fennel", "gingertea", "turmeric", "cinnamon", "cardamom", "licorice", "rosehip", "dandelion", "linden", "echinacea",
    ],
    "coffee": [
        "cappuccino", "americano", "flatwhite", "longblack", "shortblack", "doppio", "coldbrew", "nitro", "v60", "chemex",
        "aeropress", "frenchpress", "moka", "turkish", "vietnamese", "irish", "vienna", "conpanna", "bombon", "galao",
        "bica", "marocchino", "shakerato", "freddo", "frappe", "mazagran", "einspanner", "melange", "pharisauer", "cafeaulait",
    ],
    "dessert": [
        "pavlova2", "profiterole", "eclair", "macaron", "millefeuille", "cremebrulee", "pannacotta", "zabaglione", "flan", "tresleches",
        "churro", "alfajor", "brigadeiro", "banoffee", "stickytoffee", "etonmess", "lamington", "scone", "shortbread", "flapjack",
        "cobbler", "crumble", "tart", "galette", "clafoutis", "souffle", "mousse", "parfait", "sundae", "fudge",
    ],
    "subject": [
        "mathematics", "geography", "literature", "economics", "psychology", "sociology", "philosophy", "linguistics", "anthropology", "archaeology",
        "computing", "robotics", "electronics", "engineering", "architecture", "drama", "theatre", "dance", "photography", "ceramics",
        "textiles", "woodwork", "metalwork", "accounting", "commerce", "civics", "politics", "statistics", "calculus", "algebra",
    ],
    "shoe_brand": [
        "Reebok", "Converse", "NewBalance", "UnderArmour", "Skechers", "Fila", "Umbro", "Diadora", "Lotto", "Kappa",
        "Merrell", "Keen", "Teva", "Chaco", "Timberland", "Wolverine", "RedWing", "Blundstone", "Rossi", "Mongrel",
        "Clarks", "Ecco", "Geox", "Birkenstock", "Crocs", "Allbirds", "OnRunning", "Altra", "Inov8", "LaSportiva",
    ],
    "phone": [
        "Xiaomi", "Oppo", "Vivo", "Huawei", "Honor", "ZTE", "Lenovo", "Asus", "HTC", "LG",
        "BlackBerry", "Alcatel", "TCL", "Sharp", "Kyocera", "Fujitsu", "Meizu", "Nubia", "Tecno", "Infinix",
        "Itel", "Umidigi", "Doogee", "Blackview", "Ulefone", "Oukitel", "Cubot", "Wiko", "BQ", "CatPhone",
    ],
    "bird_name": [
        "Polly", "Tweety", "Rio", "Bluey", "Cocoabird", "Peaches", "Skittles", "Zazu", "Iago", "Hedwig",
        "Fawkes", "Woodstock", "BigBird", "chirpy", "Feather", "Wings", "Beaky", "Sunnyboy", "Chico", "Paco",
        "Kiko", "Niko", "Miko", "Tiki", "Riki", "Bibi", "Gigi", "Lulu", "Fifi", "Zuzu",
    ],
    "book_genre": [
        "romance", "horror", "historical", "adventure", "crime", "detective", "espionage", "dystopian", "utopian", "cyberpunk",
        "steampunk", "noir", "gothic", "parody", "fable", "mythology", "anthology", "essays", "travelogue", "cookbook",
        "selfhelp", "truecrime", "journalism", "philosophy", "science", "nature", "sports", "humour", "drama", "comics",
    ],
    "board_game": [
        "Pandemic", "TicketToRide", "Codenames", "Dixit", "Dominion", "Agricola", "PuertoRico", "PowerGrid", "Terraforming", "Gloomhaven",
        "Scythe", "Root", "Everdell", "Cascadia", "Patchwork", "Jaipur", "LostCities", "Hive", "Santorini", "Quoridor",
        "Blokus", "Qwirkle", "Rummikub", "Bananagrams", "Boggle", "Yahtzee", "Backgammon", "Mahjong", "Othello", "Mancala",
    ],
}

# Trivial English glue words excluded ONLY when constructing training salience targets.
# ZERO word lists or rules are used at inference: inference is 100% pure neural forward pass.
GLUE_WORDS = {
    "i", "i'm", "im", "i've", "ive", "i'd", "id", "me", "my", "we", "our", "us", "you", "your",
    "is", "am", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "a", "an", "the", "in", "on", "at", "to", "for", "of", "by", "as", "with", "from", "about", "into",
    "it", "it's", "its", "this", "that", "these", "those", "and", "or", "but", "if", "so", "just",
    "actually", "quick", "update", "way", "changed", "letting", "know", "things", "really", "always",
    "every", "very", "most", "best", "go", "name", "named", "called", "favourite", "favorite", "love",
    "like", "loved", "enjoy", "enjoyed", "day", "days", "time", "spare", "week", "weeks", "year", "years",
    "morning", "evenings", "afternoon", "dinner", "pocket", "yard", "school", "home", "around", "get",
    "pick", "order", "eat", "drink", "drinking", "play", "playing", "learning", "studying", "study",
    "practising", "growing", "reading", "read", "collect", "wear", "buy", "use", "carry", "drive",
    "work", "trade", "want", "visit", "list", "top", "travel", "fascinated", "world", "space", "kind",
    "stones", "gem", "meal", "dish", "beverage", "sweet", "class", "footwear", "shoes", "sneakers",
    "mobile", "budgie", "books", "game", "night", "born", "birthday", "could", "can", "when", "what",
    "where", "who", "how", "would", "up", "out", "off", "bit", "front", "happy", "count", "beats",
    "nothing", "paint", "put", "save", "room", "because", "something", "stick", "swear", "upgraded",
    "last", "lounge", "bed", "before", "rainy", "nights", "pull", "back", "cafe", "usual", "stocked",
    "keep", "brew", "telescope", "target", "coolest", "admire", "shade", "garden", "nicer", "than",
    "minutes", "ten", "right", "now", "next", "fly", "hope", "see", "weather", "during", "weekend",
    "good", "practise", "musical", "cold", "refreshes", "celebrate", "falls", "tabby", "answers",
    "first", "walking", "earlier", "rang", "visiting", "soon", "driveway", "unwind", "fun", "living",
    "earn", "professionally", "spend", "working", "writing", "moved", "based", "house", "own", "meet",
}


def build_clean_open_train_pool(
    schema: dict[str, dict],
    small_talk: list[tuple[str, str]],
    extra_texts: list[str],
) -> dict[str, list[str]]:
    """Build the clean open-vocab training value pool, strictly filtering & asserting 0% leakage."""
    forbidden: set[str] = set()
    for sc in schema.values():
        forbidden.update(v.lower() for v in sc["dev_vals"])
        forbidden.update(v.lower() for v in sc["unseen_vals"])

    texts = list(extra_texts)
    for sc in schema.values():
        for f in ("train_state", "dev_state", "held_state", "train_ask", "held_ask"):
            texts.extend(sc[f])
        if "distractor" in sc:
            texts.append(sc["distractor"])
    for u, r in small_talk:
        texts.extend([u, r])
    for t in texts:
        forbidden.update(re.findall(r"[a-z]+", t.lower()))

    pool: dict[str, list[str]] = {}
    used_global: set[str] = set()
    for attr in schema:
        base = list(schema[attr]["train_vals"])
        used_global.update(v.lower() for v in base)
        pool[attr] = base

    for attr in schema:
        for v in OPEN_TRAIN_EXTRA.get(attr, []):
            vl = v.lower()
            if vl in forbidden or vl in used_global:
                continue
            used_global.add(vl)
            pool[attr].append(v)

    # Hard startup assertion: 0% global overlap with dev, unseen, or any template/small-talk text
    for attr, vals in pool.items():
        for v in vals:
            assert v.lower() not in forbidden, f"Open-train value collision {v!r} in {attr}"
    return pool


class CaptureDoor:
    """Hooks frozen LFM3 embed_tokens & embedding_norm to inject READ_ID slots and capture (E, H)."""

    def __init__(self, model):
        lmod = language_model(model)
        self.read = None
        self.last_embed = None
        self.final = None
        self.h1 = lmod.embed_tokens.register_forward_hook(self._embed)
        self.h2 = lmod.embedding_norm.register_forward_hook(self._final)

    def _embed(self, module, args, output):
        ids = args[0]
        r = ids == READ_ID
        if not r.any() or self.read is None:
            self.last_embed = output.detach()
            return None
        out = output.clone()
        out[r] = self.read.reshape(-1, out.shape[-1]).to(out.dtype)
        self.last_embed = out.detach()
        return out

    def _final(self, module, args, output):
        self.final = output


class SaliencePointerHeldState(nn.Module):
    """Fixed-size continuous held state (M=16 read tokens total: 2 prefix + 14 data slots)."""

    def __init__(
        self,
        pad_emb: torch.Tensor,
        prefix_init: torch.Tensor,
        d: int = 2048,
        m_data: int = N_DATA_SLOTS,
        d_h: int = 256,
        d_key: int = 128,
        n_heads: int = 4,
    ):
        super().__init__()
        self.d = d
        self.m_data = m_data
        self.d_h = d_h
        self.d_key = d_key

        self.register_buffer("pad_emb", pad_emb.detach().float().clone())
        self.register_buffer("s0_val", pad_emb.detach().float().unsqueeze(0).expand(m_data, -1).clone())
        self.register_buffer("s0_key", torch.zeros(m_data, d_key))
        self.register_buffer("s0_occ", torch.zeros(m_data))

        self.mem_prefix = nn.Parameter(prefix_init.detach().float().clone())  # (N_PREFIX, d)

        self.h_ln = nn.LayerNorm(d)
        self.h_in = nn.Linear(d, d_h)
        self.bi_ln1 = nn.LayerNorm(d_h)
        self.bi_attn = nn.MultiheadAttention(d_h, n_heads, batch_first=True)
        self.bi_ln2 = nn.LayerNorm(d_h)
        self.bi_ff = nn.Sequential(nn.Linear(d_h, d_h * 2), nn.SiLU(), nn.Linear(d_h * 2, d_h))

        self.sal_head = nn.Sequential(nn.LayerNorm(d_h), nn.Linear(d_h, 128), nn.SiLU(), nn.Linear(128, 1))
        nn.init.constant_(self.sal_head[-1].bias, -2.0)

        self.key_direct = nn.Linear(d, d_h)
        self.key_head = nn.Sequential(nn.LayerNorm(d_h * 2), nn.Linear(d_h * 2, 256), nn.SiLU(), nn.Linear(256, d_key))

        self.ov_thresh = 0.72
        self.ov_scale = 20.0

    def init_state(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.s0_val, self.s0_key, self.s0_occ

    def read(self, state: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        return torch.cat([self.mem_prefix, state[0]], dim=0)

    def encode_bi(self, h_tok: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_norm = self.h_ln(h_tok)
        h = self.h_in(h_norm).unsqueeze(0)
        h_n = self.bi_ln1(h)
        h = h + self.bi_attn(h_n, h_n, h_n, need_weights=False)[0]
        h = h + self.bi_ff(self.bi_ln2(h))
        h_bi = h.squeeze(0)
        logit_sal = self.sal_head(h_bi).squeeze(-1)
        k_in = torch.cat([h_bi, F.silu(self.key_direct(h_norm))], dim=-1)
        k_tok = F.normalize(self.key_head(k_in), dim=-1)
        return h_bi, logit_sal, k_tok

    def _compact_left(self, s_val: torch.Tensor, s_key: torch.Tensor, s_occ: torch.Tensor):
        keep_idx = torch.nonzero(s_occ > 0.5, as_tuple=False).squeeze(-1)
        k = len(keep_idx)
        new_val = self.pad_emb.unsqueeze(0).expand(self.m_data, -1).clone()
        new_key = torch.zeros_like(s_key)
        new_occ = torch.zeros_like(s_occ)
        if k > 0:
            new_val[:k] = s_val[keep_idx]
            new_key[:k] = s_key[keep_idx]
            new_occ[:k] = s_occ[keep_idx]
        return new_val, new_key, new_occ

    def update(
        self,
        state: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        e_tok: torch.Tensor,
        h_tok: torch.Tensor,
        sigma: float = 0.35,
        hard_eval: bool = False,
    ):
        s_val, s_key, s_occ = state
        _, logit_sal, k_tok = self.encode_bi(h_tok)
        p_sal = torch.sigmoid(logit_sal)
        p_eff = (p_sal > 0.5).float() if hard_eval else p_sal

        # 1. Semantic in-place overwrite check
        sim_ml = (s_key @ k_tok.T) * p_eff.unsqueeze(0)
        max_sim = sim_ml.max(dim=-1).values
        if hard_eval:
            r_ov = (max_sim > self.ov_thresh).float() * s_occ
        else:
            r_ov = torch.sigmoid(self.ov_scale * (max_sim - self.ov_thresh)) * s_occ

        keep = (1.0 - r_ov).unsqueeze(-1)
        s_val_er = keep * s_val + r_ov.unsqueeze(-1) * self.pad_emb.unsqueeze(0)
        s_key_er = keep * s_key
        s_occ_er = (1.0 - r_ov) * s_occ

        if hard_eval and r_ov.max().item() > 0.5:
            s_val_er, s_key_er, s_occ_er = self._compact_left(s_val_er, s_key_er, s_occ_er)

        # 2. Differentiable free-slot pointer allocation
        free_mask = (1.0 - s_occ_er).clamp(0.0, 1.0)
        free_cum = torch.cumsum(free_mask.detach(), dim=0)
        r_tok = torch.cumsum(p_eff.detach(), dim=0)

        diff = free_cum.unsqueeze(1) - r_tok.unsqueeze(0)
        kern = torch.exp(-0.5 * (diff / sigma) ** 2)
        w = p_eff.unsqueeze(0) * free_mask.unsqueeze(1) * kern

        w_sum = w.sum(dim=-1)
        g = w_sum.clamp(0.0, 1.0)
        denom = w_sum.unsqueeze(-1) + 1e-6
        c_val = (w @ e_tok) / denom
        c_key = F.normalize((w @ k_tok) / denom, dim=-1)

        g_u = g.unsqueeze(-1)
        s_val_new = (1.0 - g_u) * s_val_er + g_u * c_val
        s_key_new = (1.0 - g_u) * s_key_er + g_u * c_key
        s_occ_new = (s_occ_er + g).clamp(0.0, 1.0)

        return (s_val_new, s_key_new, s_occ_new), dict(
            logit_sal=logit_sal, p_sal=p_sal, k_tok=k_tok, r_ov=r_ov, max_sim=max_sim, g=g
        )


class PointerMemory:
    """High-level wrapper pairing frozen LFM3 with SaliencePointerHeldState."""

    def __init__(self, lm, d_h: int = 256, d_key: int = 128):
        self.lm = lm
        self.door = CaptureDoor(lm.model)
        lmod = language_model(lm.model)
        E = lmod.embed_tokens.weight
        tok = lm.processor.tokenizer
        pad_id = tok.encode(" ", add_special_tokens=False)[0]
        pref_ids = tok.encode("Notes:", add_special_tokens=False)
        pref_ids = (pref_ids + [pad_id] * N_PREFIX)[:N_PREFIX]
        self.mem = SaliencePointerHeldState(
            E[pad_id],
            E[torch.tensor(pref_ids, device=E.device)],
            d=E.shape[1],
            m_data=N_DATA_SLOTS,
            d_h=d_h,
            d_key=d_key,
        ).to(lm.device)
        sys_text = lm.processor.apply_chat_template(
            [{"role": "system", "content": SYSTEM}], tokenize=False, add_generation_prompt=False
        )
        self._sys_len = len(tok.encode(sys_text, add_special_tokens=False))

    def init_state(self):
        return self.mem.init_state()

    def encode_session(self, session_msgs: list[dict]):
        ids = chat_ids(self.lm.processor, session_msgs, gen=False)
        self.door.read = None
        x = torch.tensor([ids], device=self.lm.device)
        with torch.no_grad():
            self.lm.model(input_ids=x, attention_mask=torch.ones_like(x), logits_to_keep=1)
        sl = min(self._sys_len, max(0, len(ids) - 4))
        e_tok = self.door.last_embed[0, sl:].float()
        h_tok = self.door.final[0, sl:].detach().float()
        return e_tok, h_tok, ids[sl:]

    def build_salience_targets(self, session_msgs: list[dict], fact_turn_indices: list[int], tids: list[int]):
        """Construct clean binary training salience targets & exact fact-turn spans (TRAINING ONLY)."""
        tok = self.lm.processor.tokenizer
        L = len(tids)
        y_sal = torch.zeros(L, device=self.lm.device)
        spans = []

        search_from = 0
        for idx, m in enumerate(session_msgs):
            if idx not in fact_turn_indices:
                continue
            content = m["content"]
            c_toks = tok.encode(content, add_special_tokens=False)
            found = None
            for j in range(search_from, max(search_from, L - len(c_toks) + 1)):
                if tids[j : j + len(c_toks)] == c_toks:
                    found = (j, j + len(c_toks))
                    search_from = j + len(c_toks)
                    break
            if found is None:
                prefix_ids = chat_ids(self.lm.processor, session_msgs[:idx], gen=False) if idx > 0 else []
                after_ids = chat_ids(self.lm.processor, session_msgs[: idx + 1], gen=False)
                st = max(0, (len(prefix_ids) if prefix_ids else self._sys_len) + 3 - self._sys_len)
                en = min(L, max(st + 1, len(after_ids) - 2 - self._sys_len))
                found = (st, en)
            st, en = found
            spans.append((st, en))

            cur_word = ""
            cur_indices: list[int] = []
            word_groups: list[tuple[str, list[int]]] = []
            for pos in range(st, en):
                piece = tok.decode([tids[pos]])
                if not piece:
                    continue
                if piece[0].isspace() or re.fullmatch(r"[^A-Za-z0-9']+", piece):
                    if cur_indices:
                        word_groups.append((cur_word, cur_indices))
                        cur_word, cur_indices = "", []
                    if re.search(r"[A-Za-z0-9]", piece):
                        cur_word = piece.strip()
                        cur_indices = [pos]
                else:
                    cur_word += piece
                    cur_indices.append(pos)
            if cur_indices:
                word_groups.append((cur_word, cur_indices))

            kept_any = False
            for w_str, idxs in word_groups:
                clean_w = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9']+$", "", w_str).lower()
                if clean_w and clean_w not in GLUE_WORDS:
                    for pos in idxs:
                        y_sal[pos] = 1.0
                    kept_any = True
            if not kept_any and word_groups:
                for pos in word_groups[-1][1]:
                    y_sal[pos] = 1.0

        return y_sal, spans

    def write(self, session_msgs: list[dict], state, hard_eval: bool = True):
        e_tok, h_tok, _ = self.encode_session(session_msgs)
        return self.mem.update(state, e_tok, h_tok, hard_eval=hard_eval)

    def save(self, path: str | Path):
        from safetensors.torch import save_file
        save_file({k: v.detach().float().cpu().contiguous() for k, v in self.mem.state_dict().items()}, str(path))

    def load(self, path: str | Path):
        from safetensors.torch import load_file
        self.mem.load_state_dict(load_file(str(path)))
