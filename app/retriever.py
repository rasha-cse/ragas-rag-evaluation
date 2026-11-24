"""A tiny keyword retriever (BM25) over the knowledge base.

Each bullet in the knowledge base becomes one chunk, prefixed with its section
heading so the chunk makes sense on its own. BM25 keeps the project
dependency-free and easy to read; swap in a vector store for real workloads.
"""

import math
import re
from collections import Counter
from pathlib import Path

KB_PATH = Path(__file__).parent / "knowledge_base.md"

_STOPWORDS = {
    "a", "an", "and", "are", "can", "do", "does", "for", "i", "if", "in", "is",
    "it", "my", "of", "on", "or", "the", "to", "what", "with", "you", "your",
    "how", "much", "there", "be", "get", "me", "any",
}


def load_chunks(path: Path = KB_PATH) -> list[str]:
    chunks, section = [], ""
    for line in path.read_text().splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
        elif line.startswith("- "):
            chunks.append(f"{section}: {line[2:].strip()}")
    return chunks


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    # Very light stemming so "files"/"file" and "deleted"/"delete" match.
    stemmed = [re.sub(r"(ing|ed|es|s)$", "", t) if len(t) > 4 else t for t in tokens]
    return [t for t in stemmed if t not in _STOPWORDS]


class BM25Retriever:
    def __init__(self, chunks: list[str], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [_tokenize(c) for c in chunks]
        self.avg_len = sum(len(d) for d in self.docs) / len(self.docs)
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def _score(self, query: list[str], doc: list[str]) -> float:
        tf = Counter(doc)
        score = 0.0
        for t in query:
            if t not in tf:
                continue
            num = tf[t] * (self.k1 + 1)
            den = tf[t] + self.k1 * (1 - self.b + self.b * len(doc) / self.avg_len)
            score += self.idf[t] * num / den
        return score

    def retrieve(self, question: str, top_k: int = 3) -> list[str]:
        query = _tokenize(question)
        ranked = sorted(
            range(len(self.chunks)),
            key=lambda i: self._score(query, self.docs[i]),
            reverse=True,
        )
        return [self.chunks[i] for i in ranked[:top_k]]
