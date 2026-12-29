# Customer Support RAG

![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)

A chatbot that answers customers' questions from a business's own documents. It cites its
sources, and it's designed to say "I don't know" instead of guessing.

![The bot answers a question about returns with a source, and says it doesn't know about gift cards](demo.svg)

The customer wrote "send back" and the document says "return". The search matches meaning, not
words. The passages and their scores are shown with every answer, so a wrong answer can be traced
to the search or to the model.

## How it works

```mermaid
flowchart LR
  subgraph index ["Once, at startup"]
    D[Documents] --> C[Chunks] --> V[(Vectors)]
  end
  subgraph ask ["For every question"]
    Q[Question] --> S[Similarity search] --> M[LLM] --> A[Answer with sources]
  end
  V --> S
```

| Stage | What happens | Tool |
|---|---|---|
| Chunking | Split documents by paragraph, keeping each document's title | Python |
| Embedding | Turn each chunk into a 384-dimension vector | `bge-small-en-v1.5`, runs locally |
| Retrieval | Pick the 3 chunks closest to the question by cosine similarity | NumPy |
| Generation | Answer from those chunks only, with citations | `gpt-oss-120b` on Groq |

All of it is in [`rag.py`](rag.py), with one function per stage and no RAG framework.

## Quick start

You need Python and a [Groq API key](https://console.groq.com/keys).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then paste your key into .env
python rag.py
```

The first run downloads the embedding model.

**Use your own documents:** replace the `.md` files in `docs/`, and describe your business in
`INSTRUCTIONS` in `rag.py`. The shoe shop in the demo is made up.

## Design decisions

**The model decides when there's no answer, not a score limit.** Search always returns 3 chunks,
even when none are relevant. Hiding low scores looks like the obvious fix, but it fails here:

| Question | In the documents? | Best score |
|---|---|---|
| Can I send back shoes after two weeks? | Yes | 0.85 |
| How much is the fastest shipping? | Yes | 0.67 |
| Do you sell gift cards? | No | 0.67 |

No limit separates the last two, so the prompt tells the model to say when the passages don't
contain the answer.

**Each chunk keeps its document's title.** "It costs 9 euros" is ambiguous on its own.
"Delivery: ... It costs 9 euros" isn't.

**Embeddings run locally.** Indexing is free, and only the question and 3 chunks are sent to Groq.

**NumPy instead of a vector database.** Comparing the question with every chunk is exact, and
fast for a small collection. A large one would need a database such as pgvector.

## Limitations and next steps

- **Exact terms:** vector search can miss product names and codes. Adding keyword search would
  make it hybrid.
- **Follow-up questions:** each question is answered on its own, without the earlier ones.
- **Evaluation:** answers have only been checked by hand on a few questions. The next step is a
  test set that scores retrieval and answers separately.
