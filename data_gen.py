"""Shared dataset generation and character-spelling utilities for 'r' counting."""

import random
import string

CURATED_STRINGS = [
    "brr",
    "r1r2",
    "rrrrr",
    "RRRRR",
    "RrrR",
    "rorrim",
    "banana",
    "ferrari",
    "raspberry",
    "strawberry",
    "hello world",
    "programming",
    "rubber ducky",
    "refrigerator",
    "r1r2r3r4r5",
    "parangaricutirimicuaro",
    "mirror mirror on the wall",
    "error 404: server unreachable",
    "supercalifragilisticexpialidocious",
    "regularly recurring rare errors require repair",
]

BASE_CHARS = string.ascii_lowercase + string.ascii_uppercase + "0123456789!-   "
R_HEAVY_CHARS = BASE_CHARS + "rrrrRRRR" * 3
NO_R_CHARS = [c for c in BASE_CHARS if c.lower() != "r"]
WORD_BANK = [
    "error", "mirror", "berry", "cherry", "carrot", "parrot", "river", "runner",
    "letter", "better", "summer", "winter", "silver", "corner", "border", "order",
    "server", "driver", "writer", "reader", "garden", "market", "target", "forest",
    "regularly", "recurring", "rare", "require", "repair", "programming", "refrigerator",
]


def count_r(text: str, case_sensitive: bool = False) -> int:
    """Count occurrences of 'r' (case-insensitive by default)."""
    return text.count("r") if case_sensitive else text.lower().count("r")


def spell(text: str, case_sensitive: bool = False) -> tuple[str, int]:
    """Spell out a string character-by-character with running 'r' count annotations."""
    tokens = []
    count = 0
    for ch in text:
        is_r = (ch == "r") if case_sensitive else (ch.lower() == "r")
        if is_r:
            count += 1
            tokens.append(f"{ch}({count})")
        else:
            tokens.append(ch)
    return f"{' '.join(tokens)}\nso the count is {count}", count


def build_eval_dataset(seed: int = 42, case_sensitive: bool = False) -> list[dict]:
    """Build the 100-string held-out evaluation benchmark (20 curated + 80 random, lengths 3..50)."""
    rng = random.Random(seed)
    alphabet = string.ascii_lowercase + "RRRrrr   123!-"
    random_strings = []
    for i in range(80):
        length = 3 + (i * 47) // 79
        random_strings.append("".join(rng.choice(alphabet) for _ in range(length)))

    return [
        {"text": s, "length": len(s), "category": "curated", "true_count": count_r(s, case_sensitive)}
        for s in CURATED_STRINGS
    ] + [
        {"text": s, "length": len(s), "category": "random", "true_count": count_r(s, case_sensitive)}
        for s in random_strings
    ]


def sample_training_string(rng: random.Random, held_out: set[str]) -> str:
    """Sample a random string (length 3..50) guaranteed not to overlap with held_out."""
    while True:
        length = rng.randint(3, 50)
        pick = rng.random()
        if pick < 0.12:
            s = "".join(rng.choice(NO_R_CHARS) for _ in range(length))
        elif pick < 0.35:
            s = "".join(rng.choice(R_HEAVY_CHARS) for _ in range(length))
        elif pick < 0.60:
            sep = rng.choice([" ", "_"])
            joined = sep.join(rng.choice(WORD_BANK) for _ in range(6))
            if len(joined) >= length:
                s = joined[:length]
            else:
                s = joined + "".join(rng.choice(BASE_CHARS) for _ in range(length - len(joined)))
        else:
            s = "".join(rng.choice(BASE_CHARS) for _ in range(length))

        if s not in held_out:
            return s
