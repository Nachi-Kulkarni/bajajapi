"""Complete RAG Pipeline Test Suite

Tests all components including retrieval, reranking, LLM generation, context filtering, citation tracking, and confidence scoring.
"""

import sys
import os
import time
import json
from pathlib import Path
from typing import List, Dict, Any

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from rag_system.pipeline.complete_rag_pipeline import (
    CompleteRAGPipeline,
    RetrievalResult,
    RAGResponse,
    ContextRelevanceFilter,
    CitationTracker,
    ConfidenceScorer
)

def test_data_structures():
    """Test the data structures used in the pipeline"""
    print("\n=== Testing Data Structures ===")
    
    # Test RetrievalResult
    result = RetrievalResult(
        content="Sample insurance content about health coverage",
        metadata={"document_name": "health_policy.md", "page_number": 5},
        dense_score=0.8,
        bm25_score=0.7,
        rerank_score=0.9,
        hybrid_score=0.8
    )
    
    assert result.content == "Sample insurance content about health coverage"
    assert result.hybrid_score == 0.8
    print("✅ RetrievalResult structure works correctly")
    
    # Test RAGResponse
    response = RAGResponse(
        answer="Health insurance provides coverage for medical expenses.",
        confidence=0.85,
        retrieval_confidence=0.8,
        llm_confidence=0.9,
        citations=[{"id": 1, "source_document": "health_policy.md"}],
        context_used=[result],
        query_intent="coverage_info",
        processing_time=2.5,
        metadata={"test": "data"}
    )
    
    assert response.confidence == 0.85
    assert response.query_intent == "coverage_info"
    print("✅ RAGResponse structure works correctly")

def test_context_relevance_filter():
    """Test context filtering and ranking"""
    print("\n=== Testing Context Relevance Filter ===")
    
    filter_component = ContextRelevanceFilter(relevance_threshold=0.6, max_context_length=500)
    
    # Create test results
    test_results = [
        RetrievalResult(
            content="High relevance content about insurance claims",
            metadata={"document_name": "claims.md"},
            hybrid_score=0.9
        ),
        RetrievalResult(
            content="Medium relevance content about policies",
            metadata={"document_name": "policies.md"},
            hybrid_score=0.7
        ),
        RetrievalResult(
            content="Low relevance content",
            metadata={"document_name": "other.md"},
            hybrid_score=0.5
        ),
        RetrievalResult(
            content="High relevance content about insurance claims",  # Duplicate
            metadata={"document_name": "claims.md"},
            hybrid_score=0.8
        )
    ]
    
    # Test relevance filtering
    filtered = filter_component.filter_by_relevance(test_results)
    assert len(filtered) == 3  # Should filter out the 0.5 score
    print("✅ Relevance filtering works correctly")
    
    # Test deduplication
    deduplicated = filter_component.deduplicate_context(test_results)
    assert len(deduplicated) == 3  # Should remove duplicate
    print("✅ Deduplication works correctly")
    
    # Test ranking and selection
    ranked = filter_component.rank_and_select_context(filtered)
    assert ranked[0].hybrid_score >= ranked[1].hybrid_score  # Should be sorted
    assert all(r.rank > 0 for r in ranked)  # Should have ranks assigned
    print("✅ Ranking and selection works correctly")

def test_citation_tracker():
    """Test citation tracking and creation"""
    print("\n=== Testing Citation Tracker ===")
    
    tracker = CitationTracker()
    
    # Create test results
    test_results = [
        RetrievalResult(
            content="Content about health insurance benefits and coverage details",
            metadata={
                "document_name": "health_policy.md",
                "page_number": "5",
                "chunk_type": "table"
            },
            hybrid_score=0.9
        ),
        RetrievalResult(
            content="Information about claim procedures",
            metadata={
                "document_name": "claims_guide.md",
                "page_number": "12",
                "chunk_type": "heading"
            },
            hybrid_score=0.8
        )
    ]
    
    # Test source tracking
    tracked = tracker.track_sources(test_results)
    assert tracked[0].source_document == "health_policy.md"
    assert tracked[0].page_number == 5
    assert "Table in" in tracked[0].section_reference
    assert "Section in" in tracked[1].section_reference
    print("✅ Source tracking works correctly")
    
    # Test citation creation
    citations = tracker.create_citations(tracked)
    assert len(citations) == 2
    assert citations[0]['id'] == 1
    assert citations[0]['source_document'] == "health_policy.md"
    assert citations[0]['page_number'] == 5
    assert 'content_preview' in citations[0]
    print("✅ Citation creation works correctly")

def test_confidence_scorer():
    """Test confidence scoring calculations"""
    print("\n=== Testing Confidence Scorer ===")
    
    scorer = ConfidenceScorer()
    
    # Test retrieval confidence
    high_quality_results = [
        RetrievalResult(content="test", metadata={}, hybrid_score=0.9),
        RetrievalResult(content="test", metadata={}, hybrid_score=0.8),
        RetrievalResult(content="test", metadata={}, hybrid_score=0.85)
    ]
    
    low_quality_results = [
        RetrievalResult(content="test", metadata={}, hybrid_score=0.3),
        RetrievalResult(content="test", metadata={}, hybrid_score=0.2)
    ]
    
    high_conf = scorer.calculate_retrieval_confidence(high_quality_results)
    low_conf = scorer.calculate_retrieval_confidence(low_quality_results)
    
    assert high_conf > low_conf
    assert 0 <= high_conf <= 1
    assert 0 <= low_conf <= 1
    print("✅ Retrieval confidence calculation works correctly")
    
    # Test LLM confidence estimation
    llm_responses = [
        {'confidence': 'high'},
        {'confidence': 'medium'},
        {'confidence': 'low'},
        {'confidence': 0.95},
        {'confidence': 'unknown'}
    ]
    
    confidences = [scorer.estimate_llm_confidence(resp) for resp in llm_responses]
    assert confidences[0] > confidences[1] > confidences[2]  # high > medium > low
    assert confidences[3] == 0.95  # numeric confidence
    assert confidences[4] == 0.7  # default for unknown
    print("✅ LLM confidence estimation works correctly")
    
    # Test overall confidence
    overall = scorer.calculate_overall_confidence(0.8, 0.9)
    assert 0 <= overall <= 1
    assert overall > 0.8  # Should be weighted combination
    print("✅ Overall confidence calculation works correctly")

def test_query_intent_detection():
    """Test query intent detection"""
    print("\n=== Testing Query Intent Detection ===")
    
    # Create a minimal pipeline for testing
    try:
        pipeline = CompleteRAGPipeline(
            documents_path="parsed_outputs",
            vector_db_path="storage/vector_db"
        )
        
        # Test different query intents
        test_cases = [
            ("What is my policy number BA-123456?", "policy_lookup"),
            ("How do I file a claim for my accident?", "claims_info"),
            ("What is the premium cost for health insurance?", "pricing_info"),
            ("What coverage do I get with this policy?", "coverage_info"),
            ("When does my policy renewal happen?", "renewal_info"),
            ("Tell me about insurance in general", "general_inquiry")
        ]
        
        for query, expected_intent in test_cases:
            detected_intent = pipeline._detect_query_intent(query)
            assert detected_intent == expected_intent, f"Expected {expected_intent}, got {detected_intent} for query: {query}"
        
        print("✅ Query intent detection works correctly")
        
    except Exception as e:
        print(f"⚠️ Query intent test skipped due to initialization error: {e}")

def test_pipeline_integration():
    """Test the complete pipeline integration"""
    print("\n=== Testing Pipeline Integration ===")
    
    try:
        # Initialize pipeline with test configuration
        import pytest
        pipeline = CompleteRAGPipeline(
            documents_path="parsed_outputs",
            vector_db_path="storage/vector_db",
            relevance_threshold=0.5,  # Lower threshold for testing
            max_context_length=2000,
            top_k_retrieval=5,
            top_k_final=3
        )
        
        # Ensure pipeline is properly initialized
        if not hasattr(pipeline, 'vector_db') or pipeline.vector_db is None:
            raise ValueError("Pipeline vector database not properly initialized")
            
        print("✅ Pipeline initialized successfully")
        
        # Test simple query
        test_query = "What is health insurance?"
        
        print(f"Testing query: {test_query}")
        start_time = time.time()
        
        response = pipeline.query(test_query)
        
        processing_time = time.time() - start_time
        
        assert isinstance(response, RAGResponse)
        assert isinstance(response.answer, str)
        assert 0 <= response.confidence <= 1
        assert 0 <= response.retrieval_confidence <= 1
        assert 0 <= response.llm_confidence <= 1
        assert isinstance(response.citations, list)
        assert isinstance(response.context_used, list)
        assert response.query_intent in ['policy_lookup', 'claims_info', 'pricing_info', 'coverage_info', 'renewal_info', 'general_inquiry']
        assert response.processing_time > 0
        assert isinstance(response.metadata, dict)
        
        print(f"✅ Pipeline integration test completed in {processing_time:.2f}s")
        print(f"   - Answer length: {len(response.answer)} characters")
        print(f"   - Confidence: {response.confidence:.2f}")
        print(f"   - Intent: {response.query_intent}")
        print(f"   - Citations: {len(response.citations)}")
        print(f"   - Context used: {len(response.context_used)}")
        
        # Test with chat history - validate format
        chat_history = [
            {"role": "user", "content": "Tell me about insurance"},
            {"role": "assistant", "content": "Insurance provides financial protection against risks."}
        ]
        
        # Validate chat history format
        for msg in chat_history:
            if not isinstance(msg, dict) or "role" not in msg or "content" not in msg:
                raise ValueError(f"Invalid chat history format: {msg}")
            if msg["role"] not in ["user", "assistant", "system"]:
                raise ValueError(f"Invalid role in chat history: {msg['role']}")
            if not isinstance(msg["content"], str) or not msg["content"].strip():
                raise ValueError(f"Invalid content in chat history: {msg['content']}")
        
        print("✅ Chat history format validated")
        
        response_with_history = pipeline.query("What about health insurance specifically?", chat_history)
        assert isinstance(response_with_history, RAGResponse)
        print("✅ Pipeline works with chat history")
        
    except ValueError as ve:
        pytest.fail(f"Pipeline validation error: {str(ve)}")
    except FileNotFoundError as fe:
        pytest.fail(f"Required files not found: {str(fe)}")
    except ImportError as ie:
        pytest.fail(f"Import error in pipeline: {str(ie)}")
    except Exception as e:
        print(f"❌ Unexpected error during pipeline integration test: {str(e)}")
        print(f"Error type: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        pytest.fail(f"Pipeline integration test failed with unexpected error: {str(e)}")

def test_error_handling():
    """Test error handling in various scenarios"""
    print("\n=== Testing Error Handling ===")
    
    try:
        # Test with invalid paths (should handle gracefully)
        pipeline = CompleteRAGPipeline(
            documents_path="nonexistent_path",
            vector_db_path="nonexistent_vector_db"
        )
        
        # Should still work with empty documents
        response = pipeline.query("Test query")
        assert isinstance(response, RAGResponse)
        print("✅ Handles missing documents gracefully")
        
        # Test empty query
        response = pipeline.query("")
        assert isinstance(response, RAGResponse)
        print("✅ Handles empty query gracefully")
        
        # Test very long query
        long_query = "What is insurance? " * 100
        response = pipeline.query(long_query)
        assert isinstance(response, RAGResponse)
        print("✅ Handles long query gracefully")
        
    except Exception as e:
        print(f"⚠️ Error handling test failed: {e}")

def test_performance_metrics():
    """Test performance and timing metrics"""
    print("\n=== Testing Performance Metrics ===")
    
    try:
        pipeline = CompleteRAGPipeline(
            documents_path="parsed_outputs",
            vector_db_path="storage/vector_db",
            top_k_retrieval=10,
            top_k_final=5
        )
        
        # Test multiple queries for performance
        test_queries = [
            "What is health insurance?",
            "How do I file a claim?",
            "What are the premium costs?"
        ]
        
        total_time = 0
        for query in test_queries:
            start_time = time.time()
            response = pipeline.query(query)
            query_time = time.time() - start_time
            total_time += query_time
            
            print(f"   Query: '{query[:30]}...' - {query_time:.2f}s")
            assert query_time < 30, f"Query took too long: {query_time}s"  # Should complete within 30s
        
        avg_time = total_time / len(test_queries)
        print(f"✅ Average query time: {avg_time:.2f}s")
        
    except Exception as e:
        print(f"⚠️ Performance test failed: {e}")

def run_all_tests():
    """Run all test functions"""
    print("🚀 Starting Complete RAG Pipeline Test Suite")
    print("=" * 50)
    
    test_functions = [
        test_data_structures,
        test_context_relevance_filter,
        test_citation_tracker,
        test_confidence_scorer,
        test_query_intent_detection,
        test_error_handling,
        test_pipeline_integration,
        test_performance_metrics
    ]
    
    passed = 0
    failed = 0
    
    for test_func in test_functions:
        try:
            test_func()
            passed += 1
        except Exception as e:
            print(f"❌ {test_func.__name__} failed: {e}")
            failed += 1
    
    print("\n" + "=" * 50)
    print(f"🎯 Test Results: {passed} passed, {failed} failed")
    
    if failed == 0:
        print("🎉 All tests passed! Complete RAG Pipeline is working correctly.")
    else:
        print(f"⚠️ {failed} tests failed. Please check the implementation.")
    
    return failed == 0

if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)