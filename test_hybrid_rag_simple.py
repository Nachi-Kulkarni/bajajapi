#!/usr/bin/env python3
"""
Simple test for enhanced hybrid RAG pipeline integration
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.rag_system.retrieval.unified_retrieval_orchestrator import (
    QueryAnalyzer, SpecialCaseBooster, QueryAnalysisResult, 
    QueryType, RetrievalStrategy
)

def test_query_analyzer_flexible_patterns():
    """Test QueryAnalyzer with flexible pattern matching"""
    print("\n=== Testing QueryAnalyzer Flexible Patterns ===")
    
    analyzer = QueryAnalyzer()
    
    # Test cases that should detect policy numbers
    test_queries = [
        "policy BA-123456789 details",
        "what is my deductible for policy XYZ-ABC-2024-001",
        "Policy number BA123456789 coverage",
        "claim settlement on 15/03/2024 for Rs. 50000",
        "section 4.2.1 coverage details",
        "premium calculation methods"
    ]
    
    for query in test_queries:
        result = analyzer.analyze_query(query)
        print(f"\nQuery: '{query}'")
        print(f"  Type: {result.query_type}")
        print(f"  Strategy: {result.strategy}")
        print(f"  Entities: {result.detected_entities}")
        print(f"  Should boost: {result.should_boost_special_cases}")
        print(f"  Special case confidence: {result.special_case_confidence}")

def test_special_case_booster():
    """Test SpecialCaseBooster functionality"""
    print("\n=== Testing SpecialCaseBooster ===")
    
    from src.rag_system.retrieval.unified_retrieval_orchestrator import RetrievalResult
    
    booster = SpecialCaseBooster()
    
    # Mock results
    results = [
        RetrievalResult(
            content="Policy BA-123456789 provides comprehensive coverage",
            score=0.7,
            metadata={"type": "policy"},
            source="policy_docs"
        ),
        RetrievalResult(
            content="General insurance information",
            score=0.8,
            metadata={"type": "general"},
            source="general_docs"
        )
    ]
    
    detected_entities = {
        'policy_numbers': ['BA-123456789'],
        'technical_terms': ['coverage']
    }
    
    boosted_results = booster.boost_results(results, detected_entities)
    
    print("\nOriginal scores:")
    for i, result in enumerate(results):
        print(f"  Result {i+1}: {result.score}")
    
    print("\nBoosted scores:")
    for i, result in enumerate(boosted_results):
        print(f"  Result {i+1}: {result.score}")

def test_hybrid_special_strategy():
    """Test HYBRID_SPECIAL strategy selection"""
    print("\n=== Testing HYBRID_SPECIAL Strategy ===")
    
    analyzer = QueryAnalyzer()
    
    # Query with both special case and technical terms
    query = "policy BA-123456789 premium calculation"
    result = analyzer.analyze_query(query)
    
    print(f"\nQuery: '{query}'")
    print(f"Strategy: {result.strategy}")
    print(f"Expected: {RetrievalStrategy.HYBRID_SPECIAL}")
    print(f"Match: {result.strategy == RetrievalStrategy.HYBRID_SPECIAL}")

def main():
    """Run all tests"""
    print("Enhanced Hybrid RAG Pipeline Integration Tests")
    print("=" * 50)
    
    try:
        test_query_analyzer_flexible_patterns()
        test_special_case_booster()
        test_hybrid_special_strategy()
        
        print("\n" + "=" * 50)
        print("All tests completed successfully!")
        
    except Exception as e:
        print(f"\nTest failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())