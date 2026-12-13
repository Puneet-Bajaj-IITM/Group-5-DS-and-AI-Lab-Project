# RAG chatbot data

Grounded, cited snake-safety answers for the app's chat screen. Code: [`src/serpentguard/rag/`](../../src/serpentguard/rag/).

## Pipeline

```text
sources.csv ──fetch──▶ raw/<id>/raw.{pdf,html} + manifest.json (sha256, retrieved_at)
            ──parse──▶ Blocks (heading | paragraph | list | table, with page numbers)
            ──chunk──▶ Chunks (never cross a heading; lists kept whole; ≤ ~256 MiniLM word pieces)
            ──tag────▶ topics, risk flags, audience, species ids (0–183, from app/assets/species.json)
            ──index──▶ build/chunks.jsonl + build/embeddings.npy (BM25 + all-MiniLM-L6-v2)

question ──understand──▶ language, English translation, intent, emergency?, species
         ──emergency?──▶ pinned first-aid cards (verbatim STG 2017 text) shown first
         ──retrieve────▶ hybrid BM25 + dense, RRF, filtered to public/policy/legal and status=current
         ──generate────▶ OpenAI-compatible LLM (Ollama by default), cited [n], in the user's language
         ──guardrails──▶ hard fail → extractive fallback; weak/uncited sentence → removed
```

| File | Role |
|---|---|
| `sources.csv` | Source registry: every candidate source with audience, authority, status and `ingest` (yes / structured / no) and why |
| `species_aliases.csv` | Extra English names and groups (for example "big four") for species linking |
| `pinned_cards.json` | Emergency cards, referenced by chunk id **and** text hash; a changed source text fails loudly. `review_status: pending` until a clinician signs off |
| `evals/retrieval_gold.jsonl` | 38 lay questions; relevance = expected source + regex over chunk text or section heading (survives re-chunking) |
| `evals/routing_cases.jsonl` | 22 emergency / non-emergency cases in English, Hindi, Tamil, Telugu and Hinglish |
| `raw/`, `build/` | Downloads and built index (git-ignored, rebuilt by the script) |

## Commands

```text
PYTHONPATH=src python scripts/build_rag_index.py [--fetch]   # ingest + embed (about 1–3 min on CPU)
PYTHONPATH=src python scripts/build_rag_index.py --species-cards [--no-embeddings]   # only the species cards (S42), no fetching
PYTHONPATH=src python -m pytest tests/test_rag.py           # offline tests, no model or network
PYTHONPATH=src python scripts/eval_rag.py retrieval         # Recall/MRR/nDCG, ablations, filter-leak probes
PYTHONPATH=src python scripts/eval_rag.py routing [--llm]   # emergency detection and language
RAG_LLM_MODEL=gemma4:e2b PYTHONPATH=src python scripts/eval_rag.py e2e   # live LLM, writes results/rag/
```

LLM settings come from the environment: `RAG_LLM_BASE_URL` (default Ollama, `http://localhost:11434/v1`),
`RAG_LLM_MODEL`, `RAG_LLM_API_KEY`, `RAG_LLM_TIMEOUT`, `RAG_LLM_REASONING_EFFORT` (default `none` on Ollama,
which stops qwen3.x spending its token budget on hidden reasoning). Any OpenAI-compatible server works.

## Design decisions

- **Audience is a hard filter, not a ranking signal.** A chunk with a dose, vial count or antivenom indication is
  re-tagged `clinician` whatever its source, and lay questions never retrieve it. Drafts (S09) are indexed but
  excluded by `status`, so conflicts can be audited without being served.
- **Multi-column and table pages** are re-read in PDF reading order; layout mode interleaves their columns mid-sentence.
- **Translation is untrusted.** Emergency detection runs on the original text (native-script keywords) as well as
  the translation. A degenerate translation is rejected and retrieval falls back to a generic query for the intent.
- **Guardrails are pattern-based and explainable**: affirmative tourniquet, cut/suck, ice/herbs, healer,
  snake-handling, pressure-bandage and "harmless" claims, plus any dose, fail the answer. A negation in the same
  sentence ("tourniquets should be avoided") clears it. Uncited or weakly grounded sentences are deleted.
  Grounding is lexical, so it is only applied to English answers.

## Known gaps

- **Not ingested yet:** WHO 2016 guidelines (S06) – the server returned an HTML page to the downloader; Indian
  Snakes (S11, S12) – JavaScript-rendered site; Wild Life (Protection) Act (S23) – timed out. Reptile Database and
  GBIF (S14, S16) are registered as structured sources but have no adapter yet.
- **Licences are unverified** for almost every source (see `licence_status`). Treat the corpus as development data.
- Grounding for Hindi/Tamil/Telugu answers is not checked automatically; small models' quality there must be
  reviewed by native speakers.
- The gold set is small (38) and its relevance patterns are lenient; numbers are indicative, not a benchmark.
