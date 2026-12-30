"""Answer generation with source citations.

Modes:
  - "extractive": return top chunks verbatim with numbered citations
  - "llm": stuff top-k chunks into a prompt, call an LLM, ask for inline cites
  - "direct": router decided no retrieval is needed (greetings, meta queries)
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .index import Chunk


@dataclass
class Answer:
    text: str
    sources: list[tuple[str, int, float]]  # (doc_path, page, score)
    mode: str
    route: str = ""


def _cite(chunk: Chunk, n: int) -> str:
    return f"[{n}] {Path(chunk.doc_path).name}, p.{chunk.page_number}"


def answer(
    query: str,
    results: list[tuple[Chunk, float]],
    mode: str = "auto",
    top_k: int = 3,
    route: str = "",
) -> Answer:
    if mode == "auto":
        mode = "llm" if _llm_available() else "extractive"
    elif mode == "llm" and not _llm_available():
        mode = "extractive"  # graceful fallback; report the mode actually used

    contexts = results[:top_k]
    sources = [(c.doc_path, c.page_number, score) for c, score in contexts]

    if route == "direct" or not contexts:
        text = (
            "I can answer questions about the indexed documents. "
            "Ask me something specific, e.g. a policy detail, fee, or deadline."
        )
        return Answer(text=text, sources=[], mode="direct", route=route)

    if mode == "llm":
        return Answer(text=_llm_answer(query, contexts), sources=sources, mode="llm", route=route)

    blocks = [
        f"{c.text}\n\n— {_cite(c, i + 1)}" for i, (c, _) in enumerate(contexts)
    ]
    return Answer(text="\n\n---\n\n".join(blocks), sources=sources, mode="extractive", route=route)


def _llm_available() -> bool:
    if not os.environ.get("OPENAI_API_KEY"):
        return False
    try:
        import openai  # noqa: F401
    except ImportError:
        return False
    return True


def _llm_answer(query: str, contexts: list[tuple[Chunk, float]]) -> str:
    from openai import OpenAI

    context_block = "\n\n".join(
        f"[{i + 1}] ({Path(c.doc_path).name}, page {c.page_number})\n{c.text}"
        for i, (c, _) in enumerate(contexts)
    )
    client = OpenAI()
    resp = client.chat.completions.create(
        model=os.environ.get("PDFBOT_MODEL", "gpt-4o-mini"),
        messages=[
            {
                "role": "system",
                "content": "Answer the question using ONLY the provided excerpts. "
                "Cite sources inline like [1]. If the answer is not in the "
                "excerpts, say so explicitly.",
            },
            {"role": "user", "content": f"Question: {query}\n\nExcerpts:\n{context_block}"},
        ],
        temperature=0,
    )
    return resp.choices[0].message.content
