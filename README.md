# PDF Chatbot — Agentic RAG over OCR'd documents

Two-stage project:

**v1 (internship, 2023)** — OCR + NLP pipeline over 200+ scanned government
documents: text-layer extraction vs OCR routing, Sentence Transformer
embeddings, cosine top-k retrieval.

**v2 (this repo)** — productized agentic layer on top of the same corpus:
query routing, hybrid dense+sparse retrieval (RRF fusion), and grounded
answers with source citations.

```
query ──► router (direct / keyword / semantic)
              │
              ├─ direct   → canned response, no retrieval
              ├─ keyword  → TF-IDF sparse search
              └─ semantic → hybrid: dense embeddings + TF-IDF, RRF fusion
                              │
                              ▼
                    top-k chunks ──► answer (extractive | LLM) + citations
```

## Setup

```bash
pip install -r requirements.txt
python generate_samples.py     # creates sample_docs/ (typed + simulated scans)
python -m pdfbot.cli build sample_docs
```

## Usage

```bash
# routed automatically — try each route:
python -m pdfbot.cli ask "hi"                                            # direct
python -m pdfbot.cli ask "FIN/2023/C-09"                                 # keyword
python -m pdfbot.cli ask "What is the contingency expenditure ceiling?"  # semantic→hybrid

# overrides:
python -m pdfbot.cli ask "..." --strategy keyword
python -m pdfbot.cli ask "..." --mode llm        # needs OPENAI_API_KEY
```

## Layout

| File | Role |
|---|---|
| `pdfbot/ingest.py` | PDF parsing: text layer (PyMuPDF) vs OCR (RapidOCR @200 DPI) |
| `pdfbot/index.py` | chunking, dense embeddings, TF-IDF sparse index, hybrid RRF search |
| `pdfbot/router.py` | query classifier → retrieval strategy |
| `pdfbot/answer.py` | extractive / LLM answers with `[n] doc, p.X` citations |
| `pdfbot/cli.py` | `build` / `ask` |
| `generate_samples.py` | synthetic typed + image-only "scan" PDFs |

## Design notes for interviews

- **Router is a cheap classifier, not an LLM call** — keeps latency low;
  retrieval is the expensive step and only runs when useful.
- **RRF over score fusion** — dense cosine and TF-IDF scores live on
  incomparable scales; rank fusion sidesteps normalization tuning.
- **Citations are structural** — every chunk carries `(doc, page, source)`
  metadata from ingest time, so grounding doesn't depend on the generator.
- **Honest limitations**: rule-based router (a learned classifier or LLM
  router is the production upgrade), fixed-size chunks, no reranker,
  OCR errors propagate into both retrieval legs.
