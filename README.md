# pdf-chatbot

Ask questions about your PDF documents — including scanned ones — and get
answers with source citations.

The system handles both digitally born PDFs (embedded text) and scanned
image PDFs (OCR), retrieves the most relevant passages using hybrid
semantic + keyword search, and returns grounded answers that point back to
the exact document and page.

## How it works

```
PDFs ──► ingest (text layer or OCR) ──► chunk ──► embed + index
                                                     │
query ──► router (direct / keyword / semantic) ──► retrieve top-k
                                                     │
                                              answer + citations
```

- **Ingestion** — PDFs with a text layer are parsed directly; image-only
  scans are rendered at 200 DPI and run through OCR (RapidOCR).
- **Retrieval** — chunks are embedded with `all-MiniLM-L6-v2` for semantic
  search and indexed with TF-IDF for exact-match lookup. Results are fused
  with reciprocal rank fusion.
- **Routing** — each query is classified first: conversational queries are
  answered directly, identifier-style queries (document numbers, section
  references) go to keyword search, and everything else uses hybrid
  retrieval.
- **Answers** — extractive mode returns the matching passages verbatim with
  `[n] file, p.X` citations. Set `OPENAI_API_KEY` to enable LLM-generated
  answers with inline citations instead.

## Setup

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

## Usage

Generate the demo documents (two typed PDFs and two simulated scans):

```bash
python generate_samples.py
```

Build the index:

```bash
python -m pdfbot.cli build sample_docs
```

Ask questions:

```bash
python -m pdfbot.cli ask "What is the per-incident ceiling for contingency expenditure?"
python -m pdfbot.cli ask "Section 42 of the Urban Development Act"
python -m pdfbot.cli ask "hi"
```

Useful flags:

| Flag | Description |
|---|---|
| `--top-k N` | Number of passages to retrieve (default 3) |
| `--mode auto\|extractive\|llm` | Answer style; `llm` needs `OPENAI_API_KEY` |
| `--strategy auto\|hybrid\|semantic\|keyword` | Override the router's retrieval choice |

## Project layout

```
pdfbot/
  ingest.py    # PDF parsing: text-layer extraction vs OCR
  index.py     # chunking, embeddings, TF-IDF, hybrid search
  router.py    # query classification → retrieval strategy
  answer.py    # extractive / LLM answers with citations
  cli.py       # build / ask commands
generate_samples.py   # creates demo PDFs (typed + simulated scans)
```

## Limitations

- Chunking is fixed-size (500 chars, 100 overlap) rather than
  structure-aware.
- The router is rule-based; unseen query types fall through to hybrid
  retrieval.
- OCR errors propagate into retrieval and answers.
- The index is in-memory/pickle — fine for thousands of chunks, not for
  large production corpora (use a vector DB like Chroma or FAISS there).
