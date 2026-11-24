"""Ragas judge model, embeddings and metrics.

Ragas metrics fall into two groups:
- Retrieval quality: did the retriever find the right chunks?
    Context Precision, Context Recall
- Generation quality: did the LLM use those chunks well?
    Faithfulness, Answer Relevancy, Factual Correctness
"""

import os

import instructor
from anthropic import AsyncAnthropic
from dotenv import load_dotenv
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    FactualCorrectness,
    Faithfulness,
)

load_dotenv()

# Minimum average score per metric. run_eval.py --check fails if any is missed.
THRESHOLDS = {
    "context_precision": 0.6,
    "context_recall": 0.7,
    "faithfulness": 0.8,
    "answer_relevancy": 0.6,
    "factual_correctness": 0.5,
}


def judge_llm():
    """The LLM that grades the chatbot. Ragas' metrics run async, so use the async client."""
    return llm_factory(
        os.getenv("JUDGE_MODEL", "claude-opus-5-5"),
        provider="anthropic",
        client=AsyncAnthropic(),
        # JSON mode puts the schema in the system prompt. Instructor's default
        # Anthropic mode forces a tool call, which current Claude models reject.
        mode=instructor.Mode.ANTHROPIC_JSON,
        max_tokens=8192,  # room for the judge's structured JSON output
    )


def embeddings():
    """Local sentence-transformers model, so no second API key is needed."""
    return HuggingFaceEmbeddings(
        model=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )


def build_metrics() -> dict:
    llm = judge_llm()
    return {
        "context_precision": ContextPrecision(llm=llm),
        "context_recall": ContextRecall(llm=llm),
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings()),
        "factual_correctness": FactualCorrectness(llm=llm),
    }


async def score_sample(metrics: dict, user_input: str, response: str,
                       retrieved_contexts: list[str], reference: str) -> dict[str, float]:
    """Score one question with every metric. Each metric takes different inputs."""
    m = metrics
    results = {
        "context_precision": await m["context_precision"].ascore(
            user_input=user_input, reference=reference, retrieved_contexts=retrieved_contexts),
        "context_recall": await m["context_recall"].ascore(
            user_input=user_input, retrieved_contexts=retrieved_contexts, reference=reference),
        "faithfulness": await m["faithfulness"].ascore(
            user_input=user_input, response=response, retrieved_contexts=retrieved_contexts),
        "answer_relevancy": await m["answer_relevancy"].ascore(
            user_input=user_input, response=response),
        "factual_correctness": await m["factual_correctness"].ascore(
            response=response, reference=reference),
    }
    return {name: float(r.value) for name, r in results.items()}
