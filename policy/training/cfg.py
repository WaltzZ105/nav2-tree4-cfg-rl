"""The only experimental change to the HKU treatment is instruction dropout."""
from functools import lru_cache
import random
from training.memory import SYSTEM, PROMPT

SEED = 20261225
GUIDANCE = 1.5
POLICY = "tree4-cfg-drop10-seed20261225-null-empty-v1"
PHYSICAL = 324
TOTAL = 9039


@lru_cache(maxsize=128)
def drops(step):
    if not 0 <= step < TOTAL:
        raise IndexError(step)
    # Source8 uses the first 152 slots of the last update. The rest are masked.
    valid = 152 if step == TOTAL - 1 else 320
    return frozenset(random.Random(SEED + step).sample(range(valid), round(valid / 10)))


def is_null(slot):
    step, j = divmod(slot, PHYSICAL)
    return j in drops(step)


def null_messages(count):
    if count not in (2, 5, 9):
        raise ValueError("Unexpected number of SimpleVLN frames")
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": PROMPT.format("<image>" * (count - 1), "<image>", "")},
    ]


def guided(hc, hu):
    if hc.shape != hu.shape or hc.shape[-1] != 512:
        raise ValueError("Expected corresponding 512-cell heatmaps")
    return hc.float() + (GUIDANCE - 1.0) * (hc.float() - hu.float())
