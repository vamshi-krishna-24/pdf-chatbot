"""Query router: classify each query and pick a retrieval strategy.

Three routes (the 'agentic' decision layer):
  - "direct"   : conversational/meta queries — skip retrieval entirely
  - "keyword"  : exact-match lookups (IDs, section numbers, quoted phrases)
  - "semantic" : everything else — dense embedding retrieval (default)

This mirrors the production pattern: cheap classifier first, expensive
retrieval only when it can help.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class Route(str, Enum):
    DIRECT = "direct"
    KEYWORD = "keyword"
    SEMANTIC = "semantic"


_DIRECT_PATTERNS = [
    r"^(hi|hello|hey|thanks|thank you|who are you|what can you do|help)\b",
    r"\b(meaning of life|joke|weather)\b",
]

# identifiers, codes, section refs, quoted exact phrases
_KEYWORD_PATTERNS = [
    r"\b[A-Z]{2,}/\d{4}",               # e.g. FIN/2023, MDA/2023
    r"\b(section|article|clause|rule|para|paragraph)\s+\d+",
    r"\b\d+(\.\d+)*\s*(mg/L|INR|per\s+\w+|%)\b",
    r"\b(is|are|does|do)\b.*\?$",       # yes/no factual lookups handled by keyword too? keep semantic
]


@dataclass
class RouteDecision:
    route: Route
    reason: str


def classify(query: str) -> RouteDecision:
    q = query.strip().lower()

    for pat in _DIRECT_PATTERNS:
        if re.search(pat, q):
            return RouteDecision(Route.DIRECT, f"matched direct pattern: {pat}")

    for pat in _KEYWORD_PATTERNS[:-1]:  # skip the yes/no pattern — those stay semantic
        if re.search(pat, query, re.IGNORECASE):
            return RouteDecision(Route.KEYWORD, f"matched keyword pattern: {pat}")

    # very short queries (1-2 words) behave like keyword lookups
    if len(q.split()) <= 2:
        return RouteDecision(Route.KEYWORD, "short query")

    return RouteDecision(Route.SEMANTIC, "default semantic route")
