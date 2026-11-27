# RAGOrchestrator

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Production RAG system with agentic multi-hop retrieval, evaluation, and observability.**

RAGOrchestrator implements advanced retrieval-augmented generation patterns for enterprise knowledge systems. Features agentic retrieval that decides when and how to retrieve, multi-hop reasoning, and comprehensive evaluation.

## Key Features

- **Agentic retrieval**: LLM decides retrieval strategy (vector, keyword, hybrid, multi-hop)
- **Skills-based document retrieval** with progressive context compression
- **Multi-hop reasoning** for complex queries requiring multiple sources
- **Evaluation suite**: Faithfulness, answer relevance, context precision/recall
- **Prompt caching** optimized for production cost efficiency
- **AWS deployment** ready (Lambda + OpenSearch / Bedrock)

## Architecture

```
Query
  │
  ▼
┌──────────────────┐
│ Retrieval Agent  │  ← Decides strategy
└──────────────────┘
  │
  ├──▶ Vector Search (embeddings)
  ├──▶ Keyword / BM25
  └──▶ Multi-hop (iterative)
  │
  ▼
┌──────────────────┐
│ Context Manager  │  ← Compression + ranking
└──────────────────┘
  │
  ▼
┌──────────────────┐
│ Generation Agent │  ← Grounded response
└──────────────────┘
```

## Quick Start

```bash
pip install -r requirements.txt

# Index documents
python -m rag_orchestrator.index \
  --docs data/knowledge_base/ \
  --index-name company-kb

# Query with agentic retrieval
python -m rag_orchestrator.query \
  --question "What are the risk factors in the latest 10-K?" \
  --strategy agentic
```

## Evaluation Metrics

- **Faithfulness**: Are claims supported by retrieved context?
- **Answer Relevance**: Does the answer address the question?
- **Context Precision**: Are retrieved chunks relevant?
- **Context Recall**: Was all necessary information retrieved?

## Tech Stack

- Python 3.11
- LangChain or LlamaIndex (optional)
- OpenAI embeddings / local alternatives
- ChromaDB / FAISS / OpenSearch
- RAGAS-inspired evaluation

## License

MIT
