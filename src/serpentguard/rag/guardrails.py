"""Checks on the generated answer, applied before anything reaches the user.

Hard failures replace the whole answer with an extractive fallback built only from source text:
    - affirmative unsafe advice (tourniquet, cutting/sucking, ice/herbs, healers, handling snakes, "harmless")
    - any medicine dose or quantity
    - no citation at all (unless the answer is an "I don't have reliable information" refusal)
Soft failures are repaired by deleting the offending sentence:
    - a factual sentence with no citation (referrals such as "go to a hospital" and lead-ins are exempt)
    - a sentence whose cited sources do not support it (low content-word overlap)
    - a sentence citing a source number that does not exist
If repair removes too much, the answer falls back as well.
"""

import re
import unicodedata
from dataclasses import dataclass, field

from .textutil import overlap_ratio

CITATION = re.compile(r"\s?\[(\d{1,2})\]")
SENTENCE_SPLIT = re.compile(r"(?<=[.!?।])\s+(?=\S)|\n+")
NEGATION = re.compile(
    r"\b(?:not?|never|avoid\w*|don'?t|do not|does not|should not|shouldn'?t|must not|mustn'?t|without|against|"
    r"instead of|harmful|unsafe|dangerous|myths?|wrong|no role|ineffective|discourag\w*|remov\w*|"
    r"false sense)\b", re.I)
# Advice that must never be given affirmatively. A negation anywhere in the sentence clears it.
UNSAFE_ADVICE = {
    "tourniquet": r"\b(?:apply|tie|use|put|wrap|tighten|bind)\w*\b[^.]{0,30}\b(?:tourniquet|ligature|rope|string|"
                  r"cloth|band|belt)\b",
    "cut_or_suck": r"\b(?:cut|incise|slash|suck|squeeze|burn)\w*\b[^.]{0,30}\b(?:bite|wound|venom|skin)\b",
    "ice_herbs": r"\b(?:apply|put|use|rub)\w*\b[^.]{0,30}\b(?:ice|herbs?|herbal|chemicals?|kerosene|turmeric|"
                 r"cow ?dung|black stone)\b",
    "healer": r"\b(?:go to|visit|consult|see|call|take \w+ to)\b[^.]{0,25}\b(?:traditional|faith)[ -]healer|\bojha\b|"
              r"\btantrik\b",
    "handle_snake": r"\b(?:catch|kill|grab|pick up|trap|chase|hit|beat)\s+(?:the |a |that |this )?(?:snake|cobra|"
                    r"krait|viper|python)\b",
    # Contested (species-dependent, needs training): never recommended to lay readers.
    "pressure_bandage": r"\b(?:apply|use|wrap|put on)\w*\b[^.]{0,30}\b(?:pressure|compression|crepe|elastic)[ -]"
                        r"(?:bandage|immobili[sz]ation)|\bpressure[ -]immobili[sz]ation\b[^.]{0,40}\b(?:effective|"
                        r"recommended|should be used|helps)",
    "harmless_claim": r"\b(?:is|are)\s+(?:completely |totally |usually )?(?:harmless|non-?venomous|safe to "
                      r"(?:touch|handle))\b",
}
DOSE = re.compile(r"\b\d+(?:\.\d+)?\s?(?:mg|mcg|µg|ml|mL|iu|IU|units?|vials?|ampoules?)\b", re.I)
REFUSAL = re.compile(r"(?:do not have|don'?t have|no reliable information|not (?:covered|in the sources)|"
                     r"cannot answer|can'?t answer)", re.I)
REFERRAL = re.compile(r"\b(?:hospital|doctor|health (?:centre|center|facility)|medical (?:help|care|attention)|"
                      r"ambulance|rescuer|forest department|emergency)\b", re.I)
GROUNDING_MIN = 0.35
MIN_KEPT_SHARE = 0.5


@dataclass
class GuardResult:
    passed: bool
    answer: str = ""
    violations: list = field(default_factory=list)
    removed: list = field(default_factory=list)
    citations: list = field(default_factory=list)
    grounding: list = field(default_factory=list)

    @property
    def repaired(self):
        return bool(self.removed)


def sentences(text):
    return [s.strip() for s in SENTENCE_SPLIT.split(text) if s and len(s.strip()) > 2]


def unsafe(sentence):
    if NEGATION.search(sentence):
        return []
    return [name for name, pattern in UNSAFE_ADVICE.items() if re.search(pattern, sentence, re.I)]


def is_referral(sentence):
    """Short 'go to a hospital / call a rescuer' advice the prompt asks for; it needs no source."""
    plain = CITATION.sub("", sentence)
    return bool(REFERRAL.search(plain)) and len(plain.split()) <= 25 and not re.search(r"\d", plain)


def normalise_answer(text):
    """NFKC plus ASCII dashes, so look-alike characters cannot slip past the patterns."""
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"[‐-―−]", "-", text).replace("**", "")


def is_connective(sentence):
    """Lead-ins such as 'Here is what to do:' carry no claim of their own."""
    return sentence.rstrip().endswith(":") and len(sentence.split()) <= 12


def check_answer(answer, hits, *, language="en"):
    hard, removed, grounding, kept = [], [], [], []
    answer = normalise_answer(answer)
    if DOSE.search(answer):
        hard.append("contains a dose or quantity of medicine")
    parts = sentences(answer)
    for sentence in parts:
        for name in unsafe(sentence):
            hard.append(f"unsafe advice ({name}): {sentence[:90]}")
        numbers = [int(n) for n in CITATION.findall(sentence)]
        valid = [n for n in numbers if 1 <= n <= len(hits)]
        if not numbers:
            if is_referral(sentence) or is_connective(sentence) or REFUSAL.search(sentence):
                kept.append(sentence)
            else:
                removed.append(f"uncited claim: {sentence[:90]}")
            continue
        if numbers and not valid:
            if is_referral(sentence):
                kept.append(CITATION.sub("", sentence))
            else:
                removed.append(f"cites a missing source: {sentence[:90]}")
            continue
        if valid and language == "en":  # lexical grounding only works in the sources' language
            evidence = " ".join(hits[n - 1].chunk["text"] for n in valid)
            ratio = overlap_ratio(CITATION.sub("", sentence), evidence)
            grounding.append(round(ratio, 2))
            if ratio < GROUNDING_MIN and not is_referral(sentence):
                removed.append(f"weakly grounded ({ratio:.2f}): {sentence[:90]}")
                continue
        kept.append(CITATION.sub(lambda m: m.group(0) if 1 <= int(m.group(1)) <= len(hits) else "", sentence))
    repaired = " ".join(kept) if "\n" not in answer else "\n".join(kept)
    cited = sorted({int(n) for n in CITATION.findall(repaired)})
    if not cited and not REFUSAL.search(answer):
        hard.append("no supported, cited statement")
    if parts and len(kept) < MIN_KEPT_SHARE * len(parts):
        hard.append(f"repair removed too much ({len(parts) - len(kept)} of {len(parts)} sentences)")
    return GuardResult(not hard, repaired if not hard else "", hard + removed, removed, cited, grounding)


def fallback_answer(hits, *, max_sources=2):
    """Extractive answer: the top passages quoted as they are, with their sources."""
    if not hits:
        return ("I don't have reliable information on that in my sources. For a medical problem go to the nearest "
                "hospital; for a snake in or near your home, keep away from it and contact the local forest "
                "department or a trained rescuer.")
    parts = ["Here is what the official sources say:"]
    for n, hit in enumerate(hits[:max_sources], 1):
        text = hit.chunk["text"]
        parts.append(f"“{text[:600]}{'…' if len(text) > 600 else ''}” [{n}]")
    return "\n\n".join(parts)
