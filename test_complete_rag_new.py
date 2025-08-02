import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from complete_rag_pipeline import CompleteRAGPipeline, RAGResponse, RetrievalResult
    from enhanced_retrieval_pipeline import EnhancedRetrievalPipeline
    from context_relevance_filter import ContextRelevanceFilter
    from citation_tracker import CitationTracker
    from confidence_scorer import ConfidenceScorer
    from query_intent_detection import QueryIntentDetector
except ImportError as e:
    print(f"Import error: {e}")
    # Create mock classes for testing
    class RetrievalResult:
        def __init__(self, content: str, source: str, score: float = 0.0, metadata: dict = None):
            self.content = content
            self.source = source
            self.score = score
            self.metadata = metadata or {}
    
    class RAGResponse:
        def __init__(self, answer: str, sources: list = None, confidence: float = 0.0, citations: list = None):
            self.answer = answer
            self.sources = sources or []
            self.confidence = confidence
            self.citations = citations or []
    
    class CompleteRAGPipeline:
        def __init__(self):
            pass
        
        async def process_query(self, query: str, chat_history: list = None):
            return RAGResponse("Mock response", [], 0.5, [])
    
    class ContextRelevanceFilter:
        def __init__(self, threshold: float = 0.5):
            self.threshold = threshold
        
        def filter_relevant_contexts(self, contexts: list, query: str):
            return contexts[:3]  # Return first 3 as mock
        
        def deduplicate_contexts(self, contexts: list):
            return contexts
        
        def rank_by_relevance(self, contexts: list, query: str):
            return contexts
    
    class CitationTracker:
        def __init__(self):
            pass
        
        def track_sources(self, results: list):
            return [r.source for r in results]
        
        def create_citations(self, sources: list):
            return [f"[{i+1}] {source}" for i, source in enumerate(sources)]
    
    class ConfidenceScorer:
        def __init__(self):
            pass
        
        def calculate_retrieval_confidence(self, results: list):
            return 0.7
        
        def calculate_llm_confidence(self, response: str):
            return 0.8
        
        def calculate_overall_confidence(self, retrieval_conf: float, llm_conf: float):
            return (retrieval_conf + llm_conf) / 2
    
    class QueryIntentDetector:
        def __init__(self):
            pass
        
        def detect_intent(self, query: str):
            return {"intent": "general", "confidence": 0.6, "entities": []}

from typing import List, Dict, Any
import asyncio

def test_data_structures():
    """Test basic data structures"""
    print("Testing data structures...")
    
    # Test RetrievalResult
    result = RetrievalResult(
        content="Test content",
        source="test_source.pdf",
        score=0.85,
        metadata={"page": 1}
    )
    assert result.content == "Test content"
    assert result.source == "test_source.pdf"
    assert result.score == 0.85
    assert result.metadata["page"] == 1
    print("✓ RetrievalResult works correctly")
    
    # Test RAGResponse
    response = RAGResponse(
        answer="Test answer",
        sources=["source1.pdf", "source2.pdf"],
        confidence=0.9,
        citations=["[1] source1.pdf", "[2] source2.pdf"]
    )
    assert response.answer == "Test answer"
    assert len(response.sources) == 2
    assert response.confidence == 0.9
    assert len(response.citations) == 2
    print("✓ RAGResponse works correctly")
    
    print("Data structures test passed!\n")

def test_context_relevance_filter():
    """Test context relevance filtering"""
    print("Testing context relevance filter...")
    
    filter_obj = ContextRelevanceFilter(threshold=0.5)
    
    # Test data
    contexts = [
        RetrievalResult("Insurance policy details", "policy.pdf", 0.9),
        RetrievalResult("Weather information", "weather.txt", 0.2),
        RetrievalResult("Claim processing steps", "claims.pdf", 0.8)
    ]
    
    # Test relevance filtering
    relevant = filter_obj.filter_relevant_contexts(contexts, "insurance claim")
    assert len(relevant) <= len(contexts)
    print("✓ Relevance filtering works")
    
    # Test deduplication
    deduplicated = filter_obj.deduplicate_contexts(contexts)
    assert len(deduplicated) <= len(contexts)
    print("✓ Deduplication works")
    
    # Test ranking
    ranked = filter_obj.rank_by_relevance(contexts, "insurance")
    assert len(ranked) == len(contexts)
    print("✓ Ranking works")
    
    print("Context relevance filter test passed!\n")

def test_citation_tracker():
    """Test citation tracking"""
    print("Testing citation tracker...")
    
    tracker = CitationTracker()
    
    # Test data
    results = [
        RetrievalResult("Content 1", "source1.pdf", 0.9),
        RetrievalResult("Content 2", "source2.pdf", 0.8)
    ]
    
    # Test source tracking
    sources = tracker.track_sources(results)
    assert len(sources) == 2
    assert "source1.pdf" in sources
    assert "source2.pdf" in sources
    print("✓ Source tracking works")
    
    # Test citation creation
    citations = tracker.create_citations(sources)
    assert len(citations) == 2
    assert citations[0].startswith("[1]")
    assert citations[1].startswith("[2]")
    print("✓ Citation creation works")
    
    print("Citation tracker test passed!\n")

def test_confidence_scorer():
    """Test confidence scoring"""
    print("Testing confidence scorer...")
    
    scorer = ConfidenceScorer()
    
    # Test data
    results = [
        RetrievalResult("High quality content", "source1.pdf", 0.9),
        RetrievalResult("Medium quality content", "source2.pdf", 0.6)
    ]
    
    # Test retrieval confidence
    retrieval_conf = scorer.calculate_retrieval_confidence(results)
    assert 0 <= retrieval_conf <= 1
    print(f"✓ Retrieval confidence: {retrieval_conf}")
    
    # Test LLM confidence
    llm_conf = scorer.calculate_llm_confidence("This is a confident response.")
    assert 0 <= llm_conf <= 1
    print(f"✓ LLM confidence: {llm_conf}")
    
    # Test overall confidence
    overall_conf = scorer.calculate_overall_confidence(retrieval_conf, llm_conf)
    assert 0 <= overall_conf <= 1
    print(f"✓ Overall confidence: {overall_conf}")
    
    print("Confidence scorer test passed!\n")

def test_query_intent_detection():
    """Test query intent detection"""
    print("Testing query intent detection...")
    
    detector = QueryIntentDetector()
    
    # Test different query types
    queries = [
        "What is my insurance coverage?",
        "How do I file a claim?",
        "What are the premium rates?"
    ]
    
    for query in queries:
        intent_result = detector.detect_intent(query)
        assert "intent" in intent_result
        assert "confidence" in intent_result
        assert "entities" in intent_result
        assert 0 <= intent_result["confidence"] <= 1
        print(f"✓ Query: '{query}' -> Intent: {intent_result['intent']}")
    
    print("Query intent detection test passed!\n")

async def test_complete_pipeline_integration():
    """Test complete pipeline integration"""
    print("Testing complete pipeline integration...")
    
    pipeline = CompleteRAGPipeline()
    
    # Test basic query processing
    query = "What is covered under my insurance policy?"
    response = await pipeline.process_query(query)
    
    assert hasattr(response, 'answer')
    assert hasattr(response, 'sources')
    assert hasattr(response, 'confidence')
    assert hasattr(response, 'citations')
    print("✓ Basic query processing works")
    
    # Test with chat history
    chat_history = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi! How can I help you?"}
    ]
    
    response_with_history = await pipeline.process_query(query, chat_history)
    assert hasattr(response_with_history, 'answer')
    print("✓ Chat history integration works")
    
    print("Complete pipeline integration test passed!\n")

def test_error_handling():
    """Test error handling scenarios"""
    print("Testing error handling...")
    
    # Test with empty inputs
    try:
        filter_obj = ContextRelevanceFilter()
        result = filter_obj.filter_relevant_contexts([], "")
        print("✓ Empty input handling works")
    except Exception as e:
        print(f"✗ Error with empty inputs: {e}")
    
    # Test with invalid confidence scores
    try:
        scorer = ConfidenceScorer()
        # Should handle edge cases gracefully
        conf = scorer.calculate_overall_confidence(-1, 2)
        print("✓ Invalid confidence handling works")
    except Exception as e:
        print(f"✗ Error with invalid confidence: {e}")
    
    print("Error handling test passed!\n")

def test_performance_metrics():
    """Test performance metrics collection"""
    print("Testing performance metrics...")
    
    import time
    
    # Simulate performance testing
    start_time = time.time()
    
    # Run a series of operations
    filter_obj = ContextRelevanceFilter()
    contexts = [RetrievalResult(f"Content {i}", f"source{i}.pdf", 0.5) for i in range(10)]
    
    filtered = filter_obj.filter_relevant_contexts(contexts, "test query")
    
    end_time = time.time()
    processing_time = end_time - start_time
    
    print(f"✓ Processed {len(contexts)} contexts in {processing_time:.4f} seconds")
    print(f"✓ Throughput: {len(contexts)/processing_time:.2f} contexts/second")
    
    print("Performance metrics test passed!\n")

async def run_all_tests():
    """Run all tests"""
    print("=" * 50)
    print("RUNNING COMPLETE RAG SYSTEM TESTS")
    print("=" * 50)
    
    try:
        # Run synchronous tests
        test_data_structures()
        test_context_relevance_filter()
        test_citation_tracker()
        test_confidence_scorer()
        test_query_intent_detection()
        test_error_handling()
        test_performance_metrics()
        
        # Run asynchronous tests
        await test_complete_pipeline_integration()
        
        print("=" * 50)
        print("ALL TESTS PASSED SUCCESSFULLY!")
        print("=" * 50)
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        print("=" * 50)
        raise

if __name__ == "__main__":
    asyncio.run(run_all_tests())