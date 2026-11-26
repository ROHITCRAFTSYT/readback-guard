import random

import pytest
from readback.normalize import canonical

from readback_guard.noise import _numerals, add_noise

SAMPLES = [
    "csa seven two charlie line up runway three one",
    "lufthansa two hotel tango tower good morning runway three one clear to land wind one seven "
    "zero degrees three knots",
    "csa seven eight eight contact bratislava one two five decimal nine six five good bye",
    "swiss one two four bravo descend four zero zero zero feet qnh one zero two one",
    "austrian three one three mike climb to flight level three four zero",
    "descend altitude one thousand five hundred feet",
]
KEYWORDS = {"level", "heading", "squawk", "qnh", "runway", "speed", "feet", "knots", "decimal"}


def meaning(text: str) -> list[str]:
    """Digits, spelled letters and value keywords: what a readback check depends on."""
    return [t for t in canonical(text) if t.isdigit() or len(t) == 1 or t in KEYWORDS]


@pytest.mark.parametrize("text", SAMPLES)
@pytest.mark.parametrize("seed", range(40))
def test_noise_never_changes_meaning(text, seed):
    noisy = add_noise(text, random.Random(seed), strength=1.0)
    assert meaning(noisy) == meaning(text)


def test_noise_actually_changes_text():
    changed = sum(add_noise(t, random.Random(s)) != t for t in SAMPLES for s in range(20))
    assert changed > 0.8 * len(SAMPLES) * 20


def test_numerals_merge_frequencies_and_keep_magnitudes():
    assert _numerals("contact one two five decimal nine six five".split()) == ["contact", "125.965"]
    assert (
        _numerals("one thousand five hundred feet".split())
        == "one thousand five hundred feet".split()
    )


def test_zero_strength_is_identity():
    for t in SAMPLES:
        assert add_noise(t, random.Random(1), strength=0.0) == t
