"""Rule-based topic and risk tagging. Deliberately transparent: every flag can be traced to a pattern."""

import re

TOPIC_RULES = {
    "first_aid": r"\bfirst[- ]aid\b|pre-?hospital|immobili[sz]|\bsplint|\breassur|bite site|\bkeep (?:the )?(?:victim|patient|limb)",
    "prevention": r"\bprevent|avoid(?:ing)? (?:bite|snake)|sleep(?:ing)? (?:under|on)|\bbed ?net|torch|gumboots|protective footwear|rodent|\bcompound\b|lowering the risk",
    "antivenom": r"\bantivenom|anti-?snake venom|\bASV\b|polyvalent|\bvials?\b",
    "clinical_signs": r"\bptosis|\bparalysis|neurotoxic|coagulopath|bleeding|\bclotting|20 ?WBCT|local swelling|necrosis|envenoming syndrome",
    "diagnosis_tests": r"\blab(?:oratory)? investigation|blood film|\bcreatinine|prothrombin|\bECG\b|\bWBCT",
    "supportive_treatment": r"\bairway|ventilat|intubat|neostigmine|atropine|\bfluids?\b|dialysis|transfusion",
    "species_id": r"\bidentif|scale pattern|morpholog|\bhood\b|\bhabitat\b|\bdistribution\b|diagnostic feature",
    "epidemiology": r"\bepidemiolog|\bmortality\b|\bburden\b|deaths? (?:per|each|every) year|incidence|surveillance",
    "legal": r"\bschedule [IVX]+\b|wild ?life \(protection\)|\bpenalt|\bsection \d+\b|\boffence",
    "rescue_relocation": r"\brescue|relocat|translocat|snake handler|\bcapture\b",
    "referral": r"\brefer(?:ral|ring)?\b|\btransport|ambulance|\bhospital\b|health facilit",
    "policy": r"\baction plan|\bstrateg|stakeholder|capacity building|\bNAPSE\b|\bprogramme\b",
}

RISK_RULES = {
    "dosing": r"\b\d+(?:\.\d+)?\s?(?:mg|mcg|µg|ml|mL|IU|units?)\b(?:/kg)?|\bdosage\b|\binitial dose\b|\bloading dose\b|\binfusion (?:rate|over)\b|\b\d+\s?vials?\b",
    "antivenom_indication": r"\bindications? for (?:giving )?(?:ASV|antivenom|anti-?snake venom)\b|\bASV (?:is|should be) (?:indicated|given|administered)\b|\bgive (?:ASV|antivenom)\b|\bstart ASV\b",
    "tourniquet": r"\btourniquet|ligature|tight(?:ly)? (?:tied|bandage)|\bconstrict(?:ing|ion) band",
    "pressure_immobilisation": r"pressure[- ]immobili[sz]ation|\bPIB\b|pressure bandage|compression bandage",
    "incision_suction": r"\bincision|\bsuction|\bsuck(?:ing)?\b|cut(?:ting)? (?:the )?(?:bite|wound)|\bexcision",
    "handling_snake": r"\bhandl(?:e|ing) (?:the |a )?snake|\bcatch(?:ing)? (?:the |a )?snake|\bkill(?:ing)? (?:the |a )?snake",
    "unproven_remedy": r"\bherbal|\btraditional healer|\bblack stone|\bmantra|\bnative medicine|\bsorcer|\bsnake charmer",
}

_TOPIC = {name: re.compile(pattern, re.I) for name, pattern in TOPIC_RULES.items()}
_RISK = {name: re.compile(pattern) if name == "dosing" else re.compile(pattern, re.I)
         for name, pattern in RISK_RULES.items()}

# Flags that make a chunk unsuitable for a lay reader whatever its source is.
CLINICIAN_ONLY_FLAGS = {"dosing", "antivenom_indication"}


def tag_text(text, section_path=()):
    """Return (topics, risk_flags) for a chunk. Section headings count as evidence for topics only."""
    topics = [name for name, rule in _TOPIC.items() if rule.search(text) or rule.search(" ".join(section_path))]
    flags = [name for name, rule in _RISK.items() if rule.search(text)]
    return sorted(set(topics)), sorted(set(flags))


def apply_tags(chunk):
    chunk.topics, chunk.risk_flags = tag_text(chunk.text, chunk.section_path)
    if CLINICIAN_ONLY_FLAGS & set(chunk.risk_flags) and chunk.audience in {"public", "policy"}:
        chunk.audience = "clinician"
    return chunk
