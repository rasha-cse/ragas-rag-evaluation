# ragas-rag-evaluation

**Evaluating a RAG chatbot with [Ragas](https://github.com/explodinggradients/ragas)**: a small, complete example project.

The app under test is a customer-support assistant for a fictional product, "Acme Cloud Storage". It is a **RAG** (retrieval-augmented generation) app:

1. A retriever finds the 3 most relevant passages in the knowledge base.
2. Claude answers the question using only those passages.

Ragas then scores both halves: **did the retriever find the right passages**, and **did the model use them well**?

> Companion project: [deepeval-geval-llm-judge](https://github.com/rasha-cse/deepeval-geval-llm-judge) evaluates the same chatbot with DeepEval's G-Eval.

## The metrics

| Metric | Question it answers | Part tested | Needs a reference answer? |
|---|---|---|---|
| **Context Precision** | Are the retrieved passages relevant, with the useful ones ranked first? | Retriever | Yes |
| **Context Recall** | Did the retriever find everything needed to answer? | Retriever | Yes |
| **Faithfulness** | Is every claim in the answer supported by the passages (no hallucinations)? | Generator | No |
| **Answer Relevancy** | Does the answer actually address the question? | Generator | No |
| **Factual Correctness** | Do the answer's facts match the reference answer? | End to end | Yes |

All scores run from 0 to 1. Claude acts as the judge for every metric. Answer Relevancy also uses a small local embedding model (`all-MiniLM-L6-v2`), so you only need one API key.

The minimum average score for each metric is set in `THRESHOLDS` in [`evals/metrics.py`](evals/metrics.py).

## Project structure

```
ragas-rag-evaluation/
├── app/
│   ├── knowledge_base.md     # Facts the bot is allowed to use
│   ├── retriever.py          # BM25 keyword retriever (one chunk per bullet)
│   └── rag_bot.py            # Retrieve + answer with Claude
├── data/
│   └── testset.json          # Questions + reference answers
├── evals/
│   └── metrics.py            # Judge LLM, embeddings, Ragas metrics, thresholds
├── tests/
│   └── test_retriever.py     # Fast retriever tests (no API key needed)
├── run_eval.py               # Runs the bot on the test set and scores it
├── .github/workflows/eval.yml  # Retriever tests + Ragas eval on every pull request
├── requirements.txt
└── .env.example
```

## Setup

```bash
git clone https://github.com/rasha-cse/ragas-rag-evaluation.git
cd ragas-rag-evaluation
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then put your ANTHROPIC_API_KEY in .env
```

`sentence-transformers` installs PyTorch, so the first install can take a few minutes. The embedding model (about 90 MB) downloads from Hugging Face on the first run.

## Run it

Try the chatbot and see which passages it retrieved:

```bash
python -m app.rag_bot "Can I get a refund after a month?"
```

Run the retriever tests (free, no API calls):

```bash
pytest tests -q
```

Run the full Ragas evaluation:

```bash
python run_eval.py
```

It prints the scores for each question, the average per metric with PASS/FAIL, and saves everything to `results/ragas_results.csv`. Add `--check` to exit with an error when any metric is below its threshold. CI uses this.

## Reading the results

The metrics tell you **where** a problem is:

- **Low Context Recall or Context Precision** → the retriever is the problem. Try a better chunking strategy, a larger `TOP_K`, or a vector search.
- **Good retrieval, low Faithfulness** → the model is adding facts that aren't in the passages. Tighten the system prompt.
- **Low Answer Relevancy** → the answer drifts off-topic or doesn't address the question.
- **Low Factual Correctness, everything else fine** → check the reference answers in `data/testset.json`.

Try breaking it on purpose: set `TOP_K = 1` in `app/rag_bot.py`, or delete "Never invent prices" from the prompt, and rerun to see which scores drop.

## Choosing models

Set these in `.env`:

- `APP_MODEL`: the model the chatbot uses (default `claude-opus-5-5`).
- `JUDGE_MODEL`: the model Ragas uses to grade (default `claude-opus-5-5`).
- `EMBEDDING_MODEL`: the local embedding model for Answer Relevancy.

## CI

`.github/workflows/eval.yml` runs two jobs on every pull request:

1. **retriever-tests**: the fast, free retriever tests.
2. **ragas-eval**: the full evaluation with `--check`. The results CSV is uploaded as a build artifact.

Add `ANTHROPIC_API_KEY` as a repository secret (**Settings → Secrets and variables → Actions**).

> Note: each evaluation run makes real API calls (7 chatbot answers plus several judge calls per metric per question), so it costs a small amount each time.

## License

MIT — see [LICENSE](LICENSE).
