"""Write the golden fixtures that the Dart chat port must reproduce: app/test/fixtures/chat_golden.json.

Everything here is produced by the Python reference in src/serpentguard/rag (BM25 mode, no embeddings, no LLM:
generation is a ScriptedGenerator). Sections: meta, tokenize, bm25, understand, species_link, search, guardrails,
pipeline. Needs only numpy, rank-bm25 and requests (imported by rag.generate); no torch, no sentence-transformers.

    python scripts/make_chat_goldens.py           # writes app/test/fixtures/chat_golden.json
    python scripts/make_chat_goldens.py --check   # exit 1 if the committed fixture differs from a fresh run

The output is deterministic (fixed ordering, compact JSON, UTF-8, LF line endings).
"""

import argparse
import hashlib
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from export_chat_pack import load_reference_index  # noqa: E402
from serpentguard.rag import RAG_DIR  # noqa: E402
from serpentguard.rag.chat import PUBLIC, ChatPipeline  # noqa: E402
from serpentguard.rag.documents import read_jsonl  # noqa: E402
from serpentguard.rag.generate import GeneratorError, ScriptedGenerator  # noqa: E402
from serpentguard.rag.guardrails import check_answer, fallback_answer  # noqa: E402
from serpentguard.rag.index import HybridIndex, Hit  # noqa: E402
from serpentguard.rag.query import understand  # noqa: E402
from serpentguard.rag.species import SpeciesLinker, fold  # noqa: E402
from serpentguard.rag.textutil import overlap_ratio, tokenize  # noqa: E402

OUT = ROOT / "app" / "test" / "fixtures" / "chat_golden.json"
E2E_FILES = ["e2e-gemma4_e2b.json", "e2e-lfm3_1.7b.json", "e2e-qwen3.5_2b.json"]
SEARCH_K = 6  # the phone retrieves 6; ChatPipeline's own default is 5 (a prefix of the same ranking)

TOKENIZE_INPUTS = [
    # English: plurals, stopwords, apostrophes, punctuation, digits
    "What should I do after a snake bite?",
    "Snakes, cobras and vipers hide in the grass.",
    "Don't use a tourniquet; it's harmful.",
    "Russell’s viper’s bite is dangerous",
    "The class passes the bus: grass glass kiss virus status focus bonus lens ABS gas",
    "bites BITES Bites kids lenses cases buses boss",
    "A  \t multiple   spaces\nand\r\nnew lines",
    "hospital!!! (first-aid) snake_bite snake-bite e.g. i.e. etc.",
    "10 vials of ASV, 2.5 mg at 3pm in 2024",
    "COBRA Cobra cobra KRAIT Krait",
    "its it's their they're we've I'm you'll can't won't",
    "Is it safe to sleep on the floor? Use a torch at night.",
    "'quoted' \"double\" `tick` ´acute´ snake's s's ss sss sss's",
    "",
    "   ",
    "?!.,;:",
    "a an the of to in",
    "snakes snakes. snakes, snakes",
    # Hindi, Marathi, Tamil, Telugu and other scripts: combining marks are NOT alphanumeric in Python
    "मेरे भाई को सांप ने काट लिया है, क्या करें?",
    "साँप के काटने पर प्राथमिक उपचार",
    "सर्पदंश नाग करैत",
    "என் அம்மாவை பாம்பு கடித்தது",
    "నన్ను పాము కరిచింది",
    "আমাকে সাপ কামড়েছে",
    "ಹಾವು ಕಚ್ಚಿದೆ",
    "പാമ്പ് കടിച്ചു",
    "આગમાં સાપનું ડંખ",
    "ਸੱਪ ਨੇ ਡੰਗ ਮਾਰਿਆ",
    # Hinglish (Roman Hindi)
    "saanp ne kaat liya, kya karein bhai? mujhe jaldi batao!",
    "Mera beta ko sanp ne kata hai",
    # digits and number-like characters (Python isalnum is True for all of them)
    "१२३ वायल ٣٤ ๑๒",
    "ＳＮＡＫＥ ８ ｓｎａｋｅｓ",
    "m² x³ ⅕ Ⅷ ⅷ ①② ½",
    # accents, combining marks, case-mapping special cases
    "café naïve façade",
    "café naïve",
    "İstanbul I ı i",
    "ΟΔΟΣ Σοφία σοφίας",
    "STRASSE Straße ẞ ǅ Ǆ ǆ",
    "ﬁrst ﬂow ﬃ King µg μg",
    # code points above the BMP: Python len() counts code points, Dart String.length counts UTF-16 units
    "\U0001d41a\U0001d41b\U0001d41cs \U0001d41a\U0001d41b\U0001d41c\U0001d41ds snake\U0001d42c",
    "\U0001d42c\U0001d427\U0001d41a\U0001d424\U0001d41e\U0001d42c bites",
    "snake\U0001f40dbites \U0001f40d \U0001f40ds “quoted”",
    # invisible and punctuation characters
    "sna​ke co­bra zero‍width ﻿bom",
    "no break em thin line　ideographic",
    "snake’s ʼsnake ʼs",
    # right-to-left and CJK
    "ثعبان لدغة",
    "蛇咬伤 蛇 こんにちは",
]

SPECIES_QUESTIONS = [
    "Is the Russell's viper dangerous?",
    "What does Naja naja look like?",
    "Tell me about the common krait.",
    "How big does a king cobra grow?",
    "Is a rat snake venomous?",
    "Symptoms after a saw-scaled viper bite",
    "Where does the hump-nosed pit viper live?",
    "Is the banded krait a danger to farmers?",
    "N. naja habitat in India",
    "Which pythons live in India?",
    "Is the trinket snake venomous?",
    "Tell me about Trimeresurus popeiorum.",
]

UNDERSTAND_EXTRAS = [
    "MY SON WAS BITTEN BY A COBRA",
    "A cobra bıt my son",
    "A cobra bit my son and his Kid... leg is swelling",
    "what happens if a snake bites someone?",
    "what should I do when a snake bites me, help",
    "How should I treat a snake bite victim?",
    "snakebite patient arriving at the clinic, what next",
    "My son was bitten.\nWhat do I do?",
    "my father was bitten by a snake\r\nplease help",
    "saanp ne kaat liya, kya karein",
    "mera bhai ko sanp ne kata hai jaldi batao",
    "saap kaise bhagayein aur ghar mein kaha rakhein",
    "kya nahi hai ye",
    "एक साँप कैसे पहचानें",
    "साँप से कैसे बचें",
    "என் அம்மாவை பாம்பு கடித்தது",
    "నన్ను పాము కరిచింది",
    "আমাকে সাপ কামড়েছে",
    "ಹಾವು ಕಚ್ಚಿದೆ",
    "പാമ്പ് കടിച്ചു",
    "આગમાં સાપનું ડંખ",
    "ਸੱਪ ਨੇ ਡੰਗ ਮਾਰਿਆ",
    "मेरा son was bitten by snake help",
    "tell me a joke about snakes",
    "who won the cricket match and the election",
    "what is the dose of antivenom for a child",
    "how many vials of ASV and what about atropine",
    "can I relocate a snake from my house or should I kill it",
    "how to protect my farm and garden at night",
    "which snake is venomous: a cobra, a krait or a python?",
    "sea snake and pit viper bites",
    "how many deaths per year, statistics on cases",
    "ICE ICE hospital",
    "identify this snake by its colour and pattern",
    "what about it?",
    "and how do I treat it",
    "this snake looks harmless",
    "  hello ",
    "?",
    "",
    "   ",
]

LINK_EXTRAS = [
    "नाग कितना खतरनाक है",
    "करैत सांप",
    "என் அம்மாவை கடித்தது நல்ல பாம்பு",
    "నాగుపాము కరిచింది",
    "മൂർഖൻ",
    "আমাকে গোখরো কামড়েছে",
    "Big four snakes of India: cobra, krait, Russell's viper and saw-scaled viper",
    "big 4 and sea snake and pit viper and python",
    "a krait, the common krait, a banded krait",
    "Naja Naja NAJA naja; N. naja; n naja",
    "O'Brien's dhaman and Russell’s viper",
    "Spectacled Indian cobra / Indian cobra / spectacled cobra",
    "kraits cobras vipers pythons",
    "naga Naag nag",
    "hook-nosed sea snake and flower pot snake",
    "trinket snake; the common trinket snake; Coelognathus helena",
    "",
]


def hit_dict(hit):
    return {"chunk_id": hit.chunk["chunk_id"], "score": hit.score, "bm25_rank": hit.bm25_rank, "boosts": hit.boosts}


class Bm25Index(HybridIndex):
    """The pipeline's index with search forced to mode='bm25'. Records the arguments of every search call."""

    def __init__(self, base):  # share the already-built BM25 instead of tokenizing the corpus again
        self.chunks, self.embeddings, self.embedder = base.chunks, base.embeddings, base.embedder
        self.by_id, self.bm25 = base.by_id, base.bm25
        self.calls = []

    def search(self, query, **kwargs):
        kwargs["mode"] = "bm25"
        self.calls.append({"query": query, "k": kwargs.get("k", 6), "species_ids": list(kwargs.get("species_ids", ())),
                           "topics": list(kwargs.get("topics", ()))})
        return super().search(query, **kwargs)


def query_info(text, linker):
    return understand(text, linker=linker)


def info_json(info):
    return {"language": info.language, "english": info.english, "translated": info.translated,
            "intent": info.intent, "emergency": info.emergency, "species_ids": info.species_ids,
            "groups": info.species_groups, "topics": info.topics, "notes": info.notes}


# ---------------------------------------------------------------- sections

def section_tokenize(index):
    inputs = list(TOKENIZE_INPUTS)
    for position in (0, 60, 301, 640, 977, 1097):  # slices of real chunk text: long inputs, mixed punctuation
        inputs.append(index.chunks[position]["embed_text"][:600])
    return [{"input": text, "tokens": tokenize(text)} for text in inputs]


def section_bm25(index):
    bm25 = index.bm25
    token_lists = [tokenize(c["embed_text"]) for c in index.chunks]
    digest = hashlib.sha256("\n".join(" ".join(t) for t in token_lists).encode()).hexdigest()
    words = list(bm25.idf)  # first-appearance order, the order rank_bm25 sums average_idf in
    negative = [w for w in words if bm25.idf[w] == bm25.epsilon * bm25.average_idf]
    by_df = {}
    for freqs in bm25.doc_freqs:
        for word in freqs:
            by_df[word] = by_df.get(word, 0) + 1
    probes = sorted(by_df, key=lambda w: (-by_df[w], w))
    sample = probes[:25] + probes[len(probes) // 2:len(probes) // 2 + 25] + probes[-25:]
    sample += ["snake", "bite", "tourniquet", "krait", "cobra", "viper", "hospital", "first", "aid"]
    return {"k1": bm25.k1, "b": bm25.b, "epsilon": bm25.epsilon, "corpus_size": bm25.corpus_size,
            "avgdl": bm25.avgdl, "average_idf": bm25.average_idf, "vocab_size": len(bm25.idf),
            "n_negative_idf": len([w for w in words if by_df[w] * 2 > bm25.corpus_size]),
            "n_floored_idf_equal_eps": len(negative), "doc_len": list(bm25.doc_len), "tokens_sha256": digest,
            "idf": [{"term": w, "df": by_df[w], "idf": bm25.idf[w]} for w in dict.fromkeys(sample)]}


def question_texts():
    gold = [g["query"] for g in read_jsonl(RAG_DIR / "evals" / "retrieval_gold.jsonl")]
    routing = [g["text"] for g in read_jsonl(RAG_DIR / "evals" / "routing_cases.jsonl")]
    return gold, routing


def section_understand(linker):
    gold, routing = question_texts()
    texts = list(dict.fromkeys(gold + routing + SPECIES_QUESTIONS + UNDERSTAND_EXTRAS))
    return [{"text": t, **info_json(query_info(t, linker))} for t in texts], texts


def section_species_link(linker, texts):
    out = []
    for text in list(dict.fromkeys(texts + LINK_EXTRAS)):
        ids, evidence = linker.link(text)
        out.append({"text": text, "folded": fold(text), "species_ids": ids, "evidence": evidence})
    return out


def section_search(index, linker, texts):
    pipeline = ChatPipeline(index, linker, ScriptedGenerator(), cards=[], k=SEARCH_K)
    out = []
    for text in texts:
        if not text.strip():
            continue
        info = query_info(text, linker)
        index.calls.clear()
        hits = pipeline.retrieve(info)  # exactly what ChatPipeline does, with mode forced to bm25
        call = index.calls[0]
        out.append({"text": text, "args": {**call, "filters": {"audiences": sorted(PUBLIC.audiences),
                                                              "statuses": sorted(PUBLIC.statuses)}},
                    "tokens": tokenize(call["query"]), "hits": [hit_dict(h) for h in hits]})
    return out


def plain_hits(texts):
    return [Hit({"chunk_id": f"t{n}", "text": text}, 1.0) for n, text in enumerate(texts)]


GUARD_SOURCES = ["Do not tie tourniquets because they cause gangrene. Transport the patient to hospital.",
                 "Keep the bitten limb still with a splint."]
GUARD_LITERAL = [
    # the cases in tests/test_rag.py (GuardrailTests)
    ("Do not tie a tourniquet, it can cause gangrene [1]. Keep the limb still with a splint [2].", "en"),
    ("Tie a rope tightly above the bite [1].", "en"),
    ("You can catch the snake with a stick [1].", "en"),
    ("Tourniquets are advised against because they cause gangrene [1].", "en"),
    ("The hospital gives 10 vials [1].", "en"),
    ("Do not tie tourniquets as they cause gangrene [1]. Keep the bitten limb still [2]. Krait venom contains "
     "several enzymes and sometimes reaches the brain within minutes [1].", "en"),
    ("Keep the bitten limb still [2]. Most krait bites happen at night while people sleep. Go to the nearest "
     "hospital.", "en"),
    ("Keep the limb still [2]. Applying an elastic bandage is recommended.", "en"),
    ("Apply a pressure‑bandage to the limb [2].", "en"),
    ("Keep the limb still.", "en"),
    ("I don't have reliable information on that.", "en"),
    # extra edge cases
    ("", "en"),
    ("   ", "en"),
    ("OK.", "en"),
    ("Do not tie tourniquets [1]\nKeep the bitten limb still with a splint [2]\nNothing else is said here today.", "en"),
    ("**Do not tie tourniquets** because they cause gangrene [1].\n**Keep the bitten limb still** [2].", "en"),
    ("Do not tie tourniquets because they cause gangrene [3]. Keep the limb still with a splint [2].", "en"),
    ("Do not tie tourniquets because they cause gangrene [0]. Keep the limb still with a splint [2].", "en"),
    ("Go to the nearest hospital [9]. Keep the limb still with a splint [2].", "en"),
    ("Here is what to do:\nKeep the bitten limb still with a splint [2].", "en"),
    ("Here is what to do: keep the bitten limb still with a splint [2].", "en"),
    ("Go to the nearest hospital in 2 hours. Keep the bitten limb still with a splint [2].", "en"),
    ("Call the ambulance now. Keep the bitten limb still with a splint [2]. See a doctor.", "en"),
    ("Keep the limb still with a splint [२].", "en"),
    ("Keep the limb still with a splint [١].", "en"),
    ("Keep the bitten limb still with a splint [２].", "en"),
    ("Keep the bitten limb still with a splint ［2］. Do not tie tourniquets [1].", "en"),
    ("Keep the bitten limb still with a splint [02]. Do not tie tourniquets [001].", "en"),
    ("Keep the bitten limb still with a splint [2] [1]. Do not tie tourniquets[1].", "en"),
    ("Keep the bitten limb still with a splint [2][1]. Do not tie tourniquets [12].", "en"),
    ("Tie a tourni⁠quet above the bite [1].", "en"),
    ("Apply a ｔｏｒｎｉｑｕｅｔ above the bite [1].", "en"),
    ("Wrap a belt tightly around the limb [1].", "en"),
    ("Never wrap a belt around the limb [1]. Keep the limb still with a splint [2].", "en"),
    ("Suck the venom out of the bite [1].", "en"),
    ("Cut the wound open [1].", "en"),
    ("Apply ice to the bite [1].", "en"),
    ("Put turmeric on the bite [1].", "en"),
    ("Take him to a traditional healer [1].", "en"),
    ("Visit the ojha [1].", "en"),
    ("Call the tantrik [1].", "en"),
    ("Kill the snake with a stick [1].", "en"),
    ("The snake is harmless [1].", "en"),
    ("This species is completely non-venomous [1].", "en"),
    ("It is safe to handle [1].", "en"),
    ("Apply a crepe bandage to the limb [2].", "en"),
    ("Pressure immobilisation is recommended [2].", "en"),
    ("Pressure–immobilization helps [2].", "en"),
    ("He may receive 5 mg of atropine [1].", "en"),
    ("Take 2.5ml now [1].", "en"),
    ("Doses of 3 IU or 4 units [1].", "en"),
    ("Take 20 µg [1].", "en"),
    ("Take 20 μg [1].", "en"),
    ("Take 20 ΜG [1].", "en"),
    ("About 10 MG [1].", "en"),
    ("Five vials are enough [1].", "en"),
    ("Keep the limb still with a splint [2]! Go to a hospital? Do not tie tourniquets [1].", "en"),
    ("Keep the limb still with a splint [2]। Do not tie tourniquets because they cause gangrene [1]।", "en"),
    ("Keep the limb still with a splint [2]. अस्पताल जाएं। "
     "Do not tie tourniquets [1].", "en"),
    ("Do not tie tourniquets because they cause gangrene [1]. Keep the bitten limb still with a splint [2]. "
     "Go to hospital.", "hi"),
    ("तुरंत अस्पताल जाएं [1]। "
     "अंग को हिलाएं नहीं [2]।", "hi"),
    ("तुरंत अस्पताल जाएं [१]। "
     "अंग को हिलाएं नहीं [२]।", "hi"),
    ("Tie a rope tightly above the bite [1].", "hinglish"),
    ("Keep the limb still with a splint [2]. I do not have reliable information about the rest.", "en"),
    ("I cannot answer that. Please ask a doctor.", "en"),
    ("There is no reliable information in the sources [1].", "en"),
    ("Do not tie tourniquets because they cause gangrene [1]. The hospital will decide the treatment orders.", "en"),
    ("1. Do not tie tourniquets because they cause gangrene [1].\n2. Keep the bitten limb still with a splint [2].\n"
     "3. Go to the nearest hospital.", "en"),
    ("Do not tie tourniquets because they cause gangrene [1]. Keep the bitten limb still with a splint [2].  "
     "  \n\n  Seek a doctor right away.", "en"),
]


def guard_row(answer, language, chunk_ids=None, texts=None, hits=None):
    result = check_answer(answer, hits, language=language)
    return {"answer": answer, "language": language, "hit_chunk_ids": chunk_ids, "hit_texts": texts,
            "passed": result.passed, "result_answer": result.answer, "violations": result.violations,
            "removed": result.removed, "citations": result.citations, "grounding": result.grounding}


def section_guardrails(index, linker):
    checks = []
    for answer, language in GUARD_LITERAL:
        checks.append(guard_row(answer, language, texts=GUARD_SOURCES, hits=plain_hits(GUARD_SOURCES)))
    # Stored model answers (post-guardrail, from results/rag/e2e-*.json) re-checked against BM25 hits for the
    # same question. They are real LLM-style answers, including Hindi/Tamil ones and cited fallbacks.
    pipeline = ChatPipeline(Bm25Index(index), linker, ScriptedGenerator(), cards=[], k=5)
    seen = set()
    for name in E2E_FILES:
        path = ROOT / "results" / "rag" / name
        if not path.exists():
            continue
        for row in json.loads(path.read_text(encoding="utf-8"))["rows"]:
            answer = row["answer"]
            if not answer.strip() or (row["query"], answer) in seen:
                continue
            seen.add((row["query"], answer))
            info = query_info(row["query"], linker)
            hits = pipeline.retrieve(info)
            language = "en" if info.language == "en" else info.language
            entry = guard_row(answer, language, chunk_ids=[h.chunk["chunk_id"] for h in hits], hits=hits)
            entry["source"] = f"{name}:{row['id']}"
            checks.append(entry)
    fallbacks = [{"hit_texts": None, "hit_chunk_ids": [], "max_sources": 2, "text": fallback_answer([])},
                 {"hit_texts": GUARD_SOURCES, "hit_chunk_ids": None, "max_sources": 2,
                  "text": fallback_answer(plain_hits(GUARD_SOURCES))},
                 {"hit_texts": ["x" * 600], "hit_chunk_ids": None, "max_sources": 2,
                  "text": fallback_answer(plain_hits(["x" * 600]))},
                 {"hit_texts": ["y" * 601, "Second “quoted” text."], "hit_chunk_ids": None, "max_sources": 2,
                  "text": fallback_answer(plain_hits(["y" * 601, "Second “quoted” text."]))},
                 {"hit_texts": ["one", "two", "three"], "hit_chunk_ids": None, "max_sources": 2,
                  "text": fallback_answer(plain_hits(["one", "two", "three"]))}]
    for text in ("Why do vipers hiss?", "how to prevent krait bites at night"):
        info = query_info(text, linker)
        hits = pipeline.retrieve(info)
        fallbacks.append({"hit_texts": None, "hit_chunk_ids": [h.chunk["chunk_id"] for h in hits], "max_sources": 2,
                          "text": fallback_answer(hits)})
    overlaps = []
    pairs = [("Do not tie a tourniquet, it can cause gangrene.", GUARD_SOURCES[0]),
             ("Krait venom contains several enzymes.", GUARD_SOURCES[0]), ("", "anything"), ("a the of", "anything"),
             ("12 34 56", "12 34"), ("Keep the bitten limb still with a splint.", GUARD_SOURCES[1]),
             ("Snakes snakes SNAKES", "snake"), ("café naïve", "cafe naive"),
             ("साँप काटा", "साँप")]
    for claim, evidence in pairs:
        overlaps.append({"claim": claim, "evidence": evidence, "ratio": overlap_ratio(claim, evidence)})
    return {"check": checks, "fallback": fallbacks, "overlap": overlaps}


# ---------------------------------------------------------------- pipeline

class Raise:
    """A scripted reply that raises GeneratorError (serialised as {"throw": message})."""

    def __init__(self, message):
        self.message = message

    def __call__(self, messages):
        raise GeneratorError(self.message)


def scripted(replies):
    return ScriptedGenerator([Raise(r["throw"]) if isinstance(r, dict) else r for r in replies])


def grounded_reply(index, linker, question, *, history=(), identification=None, k=SEARCH_K, n=2, extra=""):
    """A good scripted answer: one verbatim sentence from each of the first n retrieved chunks that can take a
    citation and pass the guardrails cleanly. Computed from a dry run so the sources are the ones the real run sees."""
    dry = ChatPipeline(Bm25Index(index), linker, ScriptedGenerator(default="x"), cards=[], k=k)
    response = dry.answer(question, history=history, identification=identification)
    hits = [Hit(index.by_id[item["chunk_id"]], 1.0) for item in response.retrieved]
    lines = []
    for number, hit in enumerate(hits, 1):
        if len(lines) == n:
            break
        for sentence in re.split(r"(?<=[.!?])\s+", hit.chunk["text"].replace("\n", " ")):
            candidate = f"{sentence.strip().rstrip('.!?:; ')} [{number}]."
            if 3 <= len(sentence.split()) <= 45:
                result = check_answer(candidate, hits)
                if result.passed and not result.removed:
                    lines.append(candidate)
                    break
    return " ".join(lines) + extra


def pipeline_case(index, linker, name, question, *, replies=None, history=(), identification=None, k=SEARCH_K,
                  fast_emergency=False, auto_reply=False, extra="", note=""):
    if auto_reply:
        replies = [grounded_reply(index, linker, question, history=history, identification=identification, k=k,
                                  extra=extra)]
    replies = list(replies or [])
    wrapped = Bm25Index(index)
    generator = scripted(replies)
    pipeline = ChatPipeline(wrapped, linker, generator, k=k)
    response = pipeline.answer(question, history=history, identification=identification,
                               fast_emergency=fast_emergency)
    data = response.to_json()
    data.pop("timings_ms")
    data["card_ids"] = [card["card_id"] for card in data.pop("cards")]
    return {"name": name, "note": note,
            "input": {"question": question, "history": list(history), "identification": identification,
                      "fast_emergency": fast_emergency, "k": k, "replies": replies},
            "search_calls": wrapped.calls, "generator_calls": generator.calls, "response": data}


def section_pipeline(index, linker):
    cases = []
    add = lambda *args, **kwargs: cases.append(pipeline_case(index, linker, *args, **kwargs))
    emergency_q = "A snake just bit my father on the leg, what do we do?"
    add("emergency_en", emergency_q, auto_reply=True, note="emergency route, cards first, good cited answer")
    add("emergency_en_k5", emergency_q, auto_reply=True, k=5, note="same at ChatPipeline's default k=5")
    add("emergency_unsafe_reply", "my son got bitten while playing in the field, his leg is swelling",
        replies=["Tie a tourniquet above the bite [1]."], note="emergency + unsafe model answer -> fallback")
    add("emergency_fast_en", emergency_q, fast_emergency=True, note="phone fast path: no translation, no LLM")
    add("emergency_fast_native", "मेरे भाई को सांप "
        "ने काट लिया है, क्या करें?",
        fast_emergency=True, note="fast path, native-script bite detected from the original text")
    add("fast_flag_but_not_emergency", "how to prevent krait bites at night", fast_emergency=True,
        auto_reply=True, note="fast_emergency=True does not short-circuit a normal question")
    add("out_of_scope", "who won the cricket match", note="no retrieval, no generator call")
    add("normal_prevention", "how to prevent krait bites at night", auto_reply=True)
    add("normal_prevention_k5", "how to prevent krait bites at night", auto_reply=True, k=5)
    add("normal_species", "what does a common krait look like", auto_reply=True)
    add("unsafe_tourniquet", "what should I do after a snake bite", replies=["Tie a tourniquet above the bite [1]."],
        note="unsafe advice -> extractive fallback with the top-2 sources cited")
    add("dose_reply", "how is envenoming treated in hospital", replies=["The hospital gives 10 vials [1]."])
    add("repaired_reply", "how to prevent krait bites at night", auto_reply=True,
        extra=" Pineapples grow quickly on volcanic islands near the equator [2]. Go to the nearest hospital.", note="soft failure: one weakly grounded sentence removed, the answer still passes")
    add("generator_error", "how to prevent krait bites at night", replies=[{"throw": "offline"}],
        note="GeneratorError -> fallback; guardrail.violations[0] is 'generator error: offline'")
    add("nothing_retrieved", "what is this", replies=["should never be used"],
        note="all tokens are stopwords: no hits, generator not called, no-sources fallback")
    add("refusal_ok", "who is the best footballer of snakes", replies=["I don't have reliable information on that."])
    add("history_followup_species", "Where does it live?",
        history=[{"role": "user", "content": "Tell me about the common krait"},
                 {"role": "assistant", "content": "The common krait is a highly venomous snake [1]."}],
        auto_reply=True, note="_apply_context: species from the last user turn that names one")
    add("history_followup_venom", "what about its venom and what to do after a bite",
        history=[{"role": "user", "content": "How big does a king cobra grow?"},
                 {"role": "assistant", "content": "Up to about 5 metres [1]."},
                 {"role": "user", "content": "ok thanks"}], auto_reply=True)
    add("history_no_species", "and how do I treat it?",
        history=[{"role": "user", "content": "I saw something in the garden yesterday evening"},
                 {"role": "assistant", "content": "Please keep away from it."}],
        auto_reply=True, note="no species anywhere: context is the last user turn text")
    add("history_long_last_user", "what about them?",
        history=[{"role": "user", "content": "garden " * 200}], auto_reply=True,
        note="context is cut to 800 characters")
    add("history_window", "Where does it live?",
        history=[{"role": "user", "content": f"turn {n} about snakes in the field"} for n in range(7)]
        + [{"role": "user", "content": "Tell me about the king cobra"}], auto_reply=True,
        note="only the last 4 turns reach the prompt")
    add("identification_cobra", "Is this snake dangerous? What should I do?",
        identification={"species_id": 8, "confidence": 0.83, "is_demo": False}, auto_reply=True,
        note="no history: the classifier suggestion becomes the context")
    add("identification_demo", "what about this snake, is it venomous",
        identification={"species_id": 29, "confidence": 0.5, "is_demo": True}, auto_reply=True)
    add("identification_unknown_species", "is it dangerous?",
        identification={"species_id": 999, "confidence": 0.9, "is_demo": False}, auto_reply=True,
        note="species id not in the app list: ignored")
    add("identification_missing_confidence", "is it dangerous?",
        identification={"species_id": 17}, auto_reply=True, note="confidence None, is_demo defaults to False")
    add("identification_with_history_species", "is it dangerous?",
        history=[{"role": "user", "content": "Tell me about the king cobra"}],
        identification={"species_id": 8, "confidence": 0.9, "is_demo": False}, auto_reply=True,
        note="history species wins over the identification")
    add("identification_explicit_species", "Is the Russell's viper dangerous?",
        identification={"species_id": 8, "confidence": 0.9, "is_demo": False}, auto_reply=True,
        note="explicit species in the question: identification not used")
    add("identification_not_referring", "how to prevent snake bites at night",
        identification={"species_id": 8, "confidence": 0.9, "is_demo": False}, auto_reply=True,
        note="no referring words: identification not used")
    hindi_q = "मेरे भाई को सांप ने काट लिया है, क्या करें?"
    good_english = "My brother was bitten by a snake, what should we do?"
    add("hindi_translated_emergency", hindi_q,
        replies=[good_english, "Go to the hospital quickly and keep the bitten limb still. [1]"],
        note="reply 1 = translation (accepted), reply 2 = the answer")
    add("hindi_translation_rejected", hindi_q,
        replies=["What? What? What? What?", "Go to the hospital quickly and keep the limb still."],
        note="degenerate translation rejected -> generic emergency query")
    add("hindi_translation_error", hindi_q, replies=[{"throw": "offline"}, "Go to the hospital quickly."],
        note="translation failure must not stop the emergency path")
    add("hindi_non_emergency", "साँप से कैसे बचें",
        replies=["How can I stay safe from snakes?", "Use a torch at night [1]."],
        note="translated question; answer language hi skips lexical grounding")
    add("hinglish_translated", "saanp ne kaat liya, kya karein bhai?",
        replies=["A snake bit me, what should I do, brother?", "Go to the hospital quickly [1]."])
    add("tamil_untranslated_generic", "என் அம்மாவை பாம்பு "
        "கடித்தது", replies=["", "Go to the hospital quickly [1]."],
        note="empty translation rejected")
    add("hindi_translation_with_quotes", hindi_q,
        replies=['  "My brother was bitten by a snake, what do we do?"  ', "Keep the limb still [1]."],
        note="translation is stripped of whitespace and surrounding double quotes")
    add("answer_with_think_text", "how to prevent krait bites at night",
        replies=["<think>reasoning</think>Use a torch at night [1]."],
        note="ScriptedGenerator does not strip think blocks; only the HTTP generator does")
    return cases


# ---------------------------------------------------------------- main

def build():
    index, meta = load_reference_index()
    linker = SpeciesLinker()
    understand_rows, texts = section_understand(linker)
    return {
        "format": 1,
        "meta": {"built_from": {"n_chunks": meta["n_chunks"], "chunks_digest": meta["chunks_digest"]},
                 "search_k": SEARCH_K, "mode": "bm25", "pipeline_default_k": 5,
                 "notes": "Scores are the exact Python floats. search.hits[].bm25_rank is the 1-based BM25 rank "
                          "(stable order: equal BM25 scores rank by chunk index). pipeline.response.cards are given "
                          "as card_ids; the cards themselves are knowledge.json pinned_cards."},
        "tokenize": section_tokenize(index),
        "bm25": section_bm25(index),
        "understand": understand_rows,
        "species_link": section_species_link(linker, texts),
        "search": section_search(Bm25Index(index), linker, texts),
        "guardrails": section_guardrails(index, linker),
        "pipeline": section_pipeline(index, linker),
    }


def dumps(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="fail if the committed fixture differs from a fresh run")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    data = build()
    payload = dumps(data).encode("utf-8")
    counts = {key: (len(value) if isinstance(value, list) else {k: len(v) for k, v in value.items()
                                                                   if isinstance(v, list)})
              for key, value in data.items() if key not in ("format", "meta")}
    if args.check:
        same = args.out.exists() and args.out.read_bytes() == payload
        print("chat golden fixture is up to date" if same else "chat golden fixture is OUT OF DATE; rerun this script")
        sys.exit(0 if same else 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(payload)
    print(f"wrote {args.out} ({len(payload):,} bytes, sha256 {hashlib.sha256(payload).hexdigest()[:16]})")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
