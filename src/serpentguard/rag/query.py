"""Query understanding: language, translation to English, intent, emergency detection, species mentions.

Emergency detection is rule-based and runs on BOTH the original text and the English translation, so a failed or
slow translation can never hide a bite. It is tuned for recall: a false alarm only shows the first-aid cards.
"""

import re
from dataclasses import dataclass, field

SCRIPTS = {
    "hi": (0x0900, 0x097F),  # Devanagari (Hindi, Marathi, Nepali)
    "bn": (0x0980, 0x09FF),
    "pa": (0x0A00, 0x0A7F),
    "gu": (0x0A80, 0x0AFF),
    "or": (0x0B00, 0x0B7F),
    "ta": (0x0B80, 0x0BFF),
    "te": (0x0C00, 0x0C7F),
    "kn": (0x0C80, 0x0CFF),
    "ml": (0x0D00, 0x0D7F),
}
LANGUAGE_NAMES = {"en": "English", "hi": "Hindi", "bn": "Bengali", "pa": "Punjabi", "gu": "Gujarati", "or": "Odia",
                  "ta": "Tamil", "te": "Telugu", "kn": "Kannada", "ml": "Malayalam", "hinglish": "Hinglish"}
# Romanised Hindi markers: common function words that are not English words.
HINGLISH = re.compile(r"\b(kya|hai|hain|nahi|nahin|mujhe|mera|meri|mere|ko|ne|se|kaise|kaha|kahan|karo|karein|"
                      r"saanp|saap|sanp|kaat|kata|kaata|liya|gaya|bachao|jaldi|abhi|aur|bhai|beta)\b", re.I)

PERSON = (r"(?:me|him|her|them|us|my\s+\w+|our\s+\w+|his\s+\w+|her\s+\w+|a\s+(?:child|kid|boy|girl|man|woman|person|"
          r"farmer|worker|friend|neighbou?r)|someone|somebody|the\s+(?:child|kid|patient|victim|baby)|"
          r"(?:i|he|she|they|we)(?:'ve|'s| have| has| was| were| am| is| got| just)?)")
BITE_EVENT = re.compile(
    r"\b(?:was|were|got|been|has been|have been|just|is|am|are)\s+(?:just\s+)?(?:bitten|bit|stung)\b"
    r"|\bbit(?:ten)?\s+" + PERSON +
    r"|\b(?:snake|cobra|krait|viper|serpent)\s+(?:has\s+|just\s+)?(?:bit|bitten|attacked|struck|stung)\b"  # past tense only: "snake bites" is generic
    r"|\bstung\s+by\s+(?:a\s+|the\s+)?(?:snake|cobra|krait|viper|serpent)\b"
    r"|\bsnake\s?bite\s+(?:victim|patient|case)\b"
    r"|\b(?:my|our|his|her)\s+\w+\s+(?:has\s+|had\s+)?(?:a\s+)?snake\s?bite\b"
    r"|\bi\s+(?:have|got)\s+(?:a\s+)?snake\s?bite\b"
    r"|\bfang\s+marks?\b", re.I)
URGENCY = re.compile(r"\b(?:help|urgent|emergency|right now|now|dying|unconscious|can'?t breathe|not breathing|"
                     r"vomiting|bleeding|swelling|swollen|drowsy|eyelids?)\b", re.I)
HYPOTHETICAL = re.compile(r"^\s*(?:what|how|which|why|when|can|could|should|is|are|do|does)\b.*\b(?:if|when)\b\s+"
                          r"(?:a|you|someone|somebody|one|people|i)\b", re.I)
NATIVE_BITE = re.compile(
    "काट|डस|डंस|सर्पदंश|सांप ने|साँप ने"          # Hindi
    "|கடித்த|கடிச்ச|பாம்பு கடி"                     # Tamil
    "|కరిచ|కాటు|పాము కాటు"                         # Telugu
    "|কামড়|দংশন"                                    # Bengali
    "|ಕಚ್ಚ|ಕಡಿ"                                     # Kannada
    "|കടിച്ച|കടി"                                   # Malayalam
    "|ડંખ|કરડ"                                       # Gujarati
    "|ਡੰਗ|ਕੱਟ",                                     # Punjabi
)
ROMAN_BITE = re.compile(r"\b(?:saa?n?p|naag|nag)\b.*\b(?:kaat|kata|kaata|kaatna|dasa|dans|dasaa)\b|\bsarpdansh\b", re.I)

INTENT_RULES = [
    ("out_of_scope", r"\b(?:cricket|movie|stock market|bitcoin|weather|recipe|election|homework|poem|joke)\b"),
    ("medical_clinician", r"\b(?:dose|dosage|how many vials|mg|ml|antivenom|anti-?snake venom|asv|neostigmine|"
                          r"atropine|ventilator|intubat|20 ?wbct|clotting test|dialysis)\b"),
    ("first_aid", r"\b(?:first aid|tourniquet|bandage|immobili[sz]e|bitten|bite (?:site|wound|mark)|what to do|"
                  r"suck|cut the|ice|hospital|ambulance|treat(?:ment)?)\b"),
    ("legal_rescue", r"\b(?:law|legal|illegal|wild ?life act|schedule|forest department|rescue|rescuer|relocat|"
                     r"catch|kill|remove|snake catcher|permit)\b"),
    ("prevention", r"\b(?:prevent|avoid|keep (?:snakes?|them) away|safe|safety|protect|repel|at night|sleep|"
                   r"footwear|torch|house|home|garden|farm|field)\b"),
    ("species_info", r"\b(?:identify|look like|looks like|colou?r|pattern|scales|venomous|poisonous|harmless|"
                     r"dangerous|species|krait|cobra|viper|python|rat snake|keelback|which snake)\b"),
    ("epidemiology", r"\b(?:how many|deaths?|statistics|burden|cases|per year|every year|incidence)\b"),
]
INTENT_TOPICS = {
    "first_aid": ["first_aid", "referral"],
    "emergency_bite": ["first_aid", "referral"],
    "prevention": ["prevention"],
    "species_info": ["species_id"],
    "legal_rescue": ["legal", "rescue_relocation"],
    "medical_clinician": ["antivenom", "supportive_treatment"],
    "epidemiology": ["epidemiology"],
    "general": [],
    "out_of_scope": [],
}


@dataclass
class QueryInfo:
    original: str
    language: str
    english: str
    translated: bool
    intent: str
    emergency: bool
    species_ids: list = field(default_factory=list)
    species_groups: list = field(default_factory=list)
    topics: list = field(default_factory=list)
    notes: list = field(default_factory=list)


def detect_language(text):
    counts = {lang: 0 for lang in SCRIPTS}
    latin = 0
    for char in text:
        code = ord(char)
        if char.isascii() and char.isalpha():
            latin += 1
            continue
        for lang, (low, high) in SCRIPTS.items():
            if low <= code <= high:
                counts[lang] += 1
                break
    lang, best = max(counts.items(), key=lambda kv: kv[1])
    if best > latin:
        return lang
    if len(HINGLISH.findall(text)) >= 2:
        return "hinglish"
    return "en"


def is_emergency(original, english):
    if NATIVE_BITE.search(original) or ROMAN_BITE.search(original):
        return True
    for text in {original, english}:
        if not text:
            continue
        if BITE_EVENT.search(text) and not (HYPOTHETICAL.search(text) and not URGENCY.search(text)):
            return True
    return False


def classify_intent(english, emergency):
    if emergency:
        return "emergency_bite"
    lowered = english.lower()
    for intent, pattern in INTENT_RULES:
        if re.search(pattern, lowered):
            return intent
    return "general"


TRANSLATE_PROMPT = ("Translate the user's message into plain English. Keep snake names, place names and numbers "
                    "exactly. Output only the translation, nothing else.")


def translate_to_english(text, generator):
    reply = generator.chat([{"role": "system", "content": TRANSLATE_PROMPT},
                            {"role": "user", "content": text}], temperature=0.0, max_tokens=300)
    return reply.strip().strip('"').strip()


def bad_translation(source, english):
    """Reject empty, non-English or degenerate ("What? What? What?") translations."""
    words = re.findall(r"[a-z']+", english.lower())
    if len(words) < 2 or detect_language(english) not in {"en"}:
        return True
    if len(words) >= 4 and len(set(words)) / len(words) < 0.5:
        return True
    return len(english) > 6 * max(20, len(source))


# Used for retrieval when a non-English question could not be translated reliably.
INTENT_QUERIES = {
    "emergency_bite": "first aid after a snake bite and getting to hospital",
    "first_aid": "snakebite first aid what to do and what not to do",
    "prevention": "how to prevent snakebites and keep snakes away from the house",
    "species_info": "how to identify venomous snakes in India",
    "legal_rescue": "snake rescue and what to do when a snake enters the house",
    "general": "snakebite prevention and first aid",
}


def understand(text, *, generator=None, linker=None):
    language = detect_language(text)
    english, translated, notes = text, False, []
    if language != "en":
        if generator is None:
            notes.append("no translator available; using the original text")
        else:
            try:
                candidate = translate_to_english(text, generator)
                if bad_translation(text, candidate):
                    notes.append(f"translation rejected: {candidate[:60]!r}")
                else:
                    english, translated = candidate, True
            except Exception as error:  # a translation failure must not stop the emergency path
                notes.append(f"translation failed: {type(error).__name__}")
    emergency = is_emergency(text, english)
    intent = classify_intent(english, emergency)
    if language != "en" and not translated:
        # Retrieval cannot use text it cannot read: ask a generic question for the intent instead.
        intent = "emergency_bite" if emergency else (intent if intent in INTENT_QUERIES else "general")
        english = INTENT_QUERIES[intent]
        notes.append("retrieval used the generic question for the detected intent")
    species_ids, groups = [], []
    if linker is not None:
        ids_a, evidence_a = linker.link(english)
        ids_b, evidence_b = linker.link(text) if translated else ([], [])
        species_ids = sorted(set(ids_a) | set(ids_b))
        groups = sorted({e["alias"] for e in evidence_a + evidence_b if e["kind"] == "group"})
    return QueryInfo(text, language, english, translated, intent, emergency, species_ids, groups,
                     INTENT_TOPICS.get(intent, []), notes)
