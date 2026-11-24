"""Fast, free tests for the retriever (no API key, no LLM calls).

Catching retrieval problems here is cheaper than finding them in the Ragas run.
"""

import pytest

from app.retriever import BM25Retriever, load_chunks

RETRIEVER = BM25Retriever(load_chunks())

CASES = [
    ("How much does the Pro plan cost?", "$9 per user per month"),
    ("Can I get a refund if I cancel after two months?", "within 14 days"),
    ("I accidentally deleted a file last week. Can I get it back?", "30 days"),
    ("What's the biggest file I can upload on the Free plan?", "2 GB on Free"),
    ("Can I put a password on a shared link?", "password and an expiry date"),
    ("Which plan includes SSO and phone support?", "single sign-on"),
]


def test_every_bullet_becomes_a_chunk():
    chunks = load_chunks()
    assert len(chunks) == 13
    assert all(":" in c for c in chunks)  # each chunk carries its section name


@pytest.mark.parametrize("question,expected", CASES)
def test_relevant_chunk_is_in_top_3(question, expected):
    contexts = RETRIEVER.retrieve(question, top_k=3)
    assert any(expected in c for c in contexts), contexts
