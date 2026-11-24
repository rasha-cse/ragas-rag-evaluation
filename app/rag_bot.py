"""The RAG application under test: Acme Cloud Storage's support assistant.

1. Retrieve the most relevant knowledge-base chunks for the question.
2. Ask Claude to answer using only those chunks.
3. Return both the answer and the chunks, because Ragas needs the
   retrieved contexts to judge faithfulness and retrieval quality.
"""

import os
from dataclasses import dataclass

import anthropic
from dotenv import load_dotenv

from app.retriever import BM25Retriever, load_chunks

load_dotenv()

TOP_K = 3

SYSTEM_PROMPT = """You are the customer-support assistant for Acme Cloud Storage.

Answer only from the passages in <context>. If they don't contain the answer,
say you don't know and suggest contacting support@acme.example. Be friendly and
concise (at most 4 sentences). Never invent prices, limits or policies."""

_retriever = BM25Retriever(load_chunks())
_client = anthropic.Anthropic()


@dataclass
class RagResult:
    response: str
    retrieved_contexts: list[str]


def ask(question: str) -> RagResult:
    contexts = _retriever.retrieve(question, top_k=TOP_K)
    context_block = "\n".join(f"- {c}" for c in contexts)
    response = _client.messages.create(
        model=os.getenv("APP_MODEL", "claude-opus-5-5"),
        max_tokens=1024,
        output_config={"effort": "low"},
        system=SYSTEM_PROMPT,
        messages=[{
            "role": "user",
            "content": f"<context>\n{context_block}\n</context>\n\nQuestion: {question}",
        }],
    )
    if response.stop_reason == "refusal":
        text = "Sorry, I can't help with that request."
    else:
        text = "".join(b.text for b in response.content if b.type == "text").strip()
    return RagResult(response=text, retrieved_contexts=contexts)


if __name__ == "__main__":
    import sys

    result = ask(" ".join(sys.argv[1:]) or "How much does the Pro plan cost?")
    print("Retrieved contexts:")
    for c in result.retrieved_contexts:
        print("  -", c)
    print("\nAnswer:", result.response)
