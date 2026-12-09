"""Syllabified IPA strings in Kokoro's phoneme conventions.

Target words are written with syllable dots and a stress mark *before the
stressed vowel* (Kokoro / misaki / espeak convention), e.g. ``an.kˈo.ra``.
Dots are only for our bookkeeping and are removed before synthesis.
"""
from __future__ import annotations

from dataclasses import dataclass

PRIMARY = "ˈ"
SECONDARY = "ˌ"
STRESS_MARKS = {PRIMARY, SECONDARY}
SYLLABLE_SEP = "."
LENGTH = "ː"

# Vowel symbols used by Kokoro for Italian (espeak) and American English (misaki).
# Capital letters are misaki's diphthong symbols (A=eɪ, I=aɪ, O=oʊ, W=aʊ, Y=ɔɪ, Q=əʊ);
# ᵊ is misaki's syllabic schwa (as in pɹˈɛzᵊnt).
VOWELS = set("aeiouɛɔɑæəɪʊʌɜɐɒøœyɨʉɯɤ") | set("AIOWYQ") | {"ᵊ"}


@dataclass(frozen=True)
class Syllable:
    index: int   # 1-based position in the word
    text: str    # as written, including any stress mark
    stress: int  # 0 = unstressed, 1 = primary, 2 = secondary


def strip_syllables(ipa: str) -> str:
    """Remove syllable dots: the string Kokoro will actually read."""
    return ipa.replace(SYLLABLE_SEP, "")


def segments(ipa: str) -> str:
    """Segmental content only (no dots, no stress marks)."""
    return "".join(c for c in ipa if c not in STRESS_MARKS and c != SYLLABLE_SEP)


def parse_syllables(ipa: str) -> list[Syllable]:
    out = []
    for i, text in enumerate(ipa.split(SYLLABLE_SEP), start=1):
        if not text:
            raise ValueError(f"empty syllable in {ipa!r}")
        stress = 1 if PRIMARY in text else 2 if SECONDARY in text else 0
        if not any(c in VOWELS for c in text):
            raise ValueError(f"syllable {text!r} in {ipa!r} has no vowel")
        out.append(Syllable(i, text, stress))
    return out


def primary_stress(ipa: str) -> int:
    """1-based index of the syllable carrying primary stress."""
    hits = [s.index for s in parse_syllables(ipa) if s.stress == 1]
    if len(hits) != 1:
        raise ValueError(f"expected exactly one primary stress in {ipa!r}, got {hits}")
    return hits[0]


def check_stress_mark_placement(ipa: str) -> None:
    """Kokoro expects the stress mark immediately before a vowel."""
    plain = strip_syllables(ipa)
    for i, c in enumerate(plain):
        if c in STRESS_MARKS:
            if i + 1 >= len(plain) or plain[i + 1] not in VOWELS:
                raise ValueError(f"stress mark not followed by a vowel in {ipa!r}")


def unknown_symbols(ps: str, vocab) -> list[str]:
    """Symbols Kokoro would silently drop (it filters out-of-vocab characters)."""
    return sorted({c for c in ps if c not in vocab})


@dataclass(frozen=True)
class SpanInSentence:
    syllable: int        # 1-based syllable index in the target word
    start: int           # char offset in the sentence string (inclusive)
    end: int             # char offset (exclusive)
    nucleus_start: int   # first char of the nucleus, stress mark included
    nucleus_end: int     # exclusive


def build_sentence(ipa_template: str, target_ipa: str) -> tuple[str, list[SpanInSentence], tuple[int, int]]:
    """Insert the target word into a carrier template containing ``{w}``.

    Returns the sentence phoneme string, the char spans of each target syllable
    and of its nucleus, and the (start, end) span of the whole word.
    """
    if ipa_template.count("{w}") != 1:
        raise ValueError(f"template must contain exactly one {{w}}: {ipa_template!r}")
    offset = ipa_template.index("{w}")
    word = strip_syllables(target_ipa)
    sentence = ipa_template.replace("{w}", word)

    spans = []
    pos = offset
    for syl in parse_syllables(target_ipa):
        start, end = pos, pos + len(syl.text)
        chars = syl.text
        # nucleus = maximal run of vowels (plus a preceding stress mark and a following length mark)
        first_v = next(i for i, c in enumerate(chars) if c in VOWELS)
        last_v = first_v
        while last_v + 1 < len(chars) and (chars[last_v + 1] in VOWELS or chars[last_v + 1] == LENGTH):
            last_v += 1
        n_start = first_v - 1 if first_v > 0 and chars[first_v - 1] in STRESS_MARKS else first_v
        spans.append(SpanInSentence(syl.index, start, end, start + n_start, start + last_v + 1))
        pos = end
    return sentence, spans, (offset, offset + len(word))
