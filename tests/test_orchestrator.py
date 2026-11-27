"""Tests for RAGOrchestrator."""

import pytest
from rag_orchestrator.orchestrator import RAGOrchestrator, RetrievalStrategy


def test_strategy_decision():
    rag = RAGOrchestrator()
    strategy = rag.retrieval.decide_strategy("Compare the risk factors of company A versus company B")
    assert strategy == RetrievalStrategy.MULTI_HOP


def test_simple_query():
    rag = RAGOrchestrator()
    result = rag.query("What is the revenue growth?", strategy=RetrievalStrategy.VECTOR)
    assert "answer" in result
    assert "sources" in result
    assert result["strategy"] == "vector"


def test_agentic_query():
    rag = RAGOrchestrator()
    result = rag.query("Explain the key risks in the latest 10-K filing in detail")
    assert result["answer"]
    assert len(result["sources"]) > 0
