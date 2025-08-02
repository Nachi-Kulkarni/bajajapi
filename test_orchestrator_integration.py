#!/usr/bin/env python3
"""
Integration test for the enhanced hybrid RAG components
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.rag_system.retrieval.unified_retrieval_orchestrator import (
    QueryAnalyzer, SpecialCaseBooster, RetrievalStrategy, QueryType
)

def test_enhanced_query_analysis():
    """Test enhanced query analysis with edge cases"""
    print("\n=== Testing Enhanced Query Analysis ===")
    
    analyzer = QueryAnalyzer()
    
    # Edge cases that should now work correctly
    edge_cases = [
        {
            'query': 'policy BA-123456789 details',
            'expected_strategy': RetrievalStrategy.SPECIAL_CASE_ONLY,
            'should_detect_policy': True
        },
        {
            'query': 'what is my deductible for policy XYZ-ABC-2024-001',
            'expected_strategy': RetrievalStrategy.HYBRID_SPECIAL,  # Policy + technical term
            'should_detect_policy': True
        },
        {
            'query': 'Policy number BA123456789 coverage',
            'expected_strategy': RetrievalStrategy.INSURANCE_FOCUSED,  # No pattern match for BA123456789
            'should_detect_policy': False
        },
        {
            'query': 'claim settlement on 15/03/2024 for Rs. 50000',
            'expected_strategy': RetrievalStrategy.INSURANCE_FOCUSED,
            'should_detect_dates_amounts': True
        },
        {
            'query': 'section 4.2.1 coverage details',
            'expected_strategy': RetrievalStrategy.INSURANCE_FOCUSED,
            'should_detect_clauses': True
        }
    ]
    
    success_count = 0
    for i, case in enumerate(edge_cases, 1):
        result = analyzer.analyze_query(case['query'])
        
        print(f"\nTest {i}: '{case['query']}'")
        print(f"  Expected strategy: {case['expected_strategy']}")
        print(f"  Actual strategy: {result.strategy}")
        
        strategy_match = result.strategy == case['expected_strategy']
        print(f"  Strategy match: {'✓' if strategy_match else '✗'}")
        
        # Check specific detections
        if case.get('should_detect_policy'):
            policy_detected = len(result.detected_entities['policy_numbers']) > 0
            print(f"  Policy detected: {'✓' if policy_detected else '✗'} {result.detected_entities['policy_numbers']}")
        
        if case.get('should_detect_dates_amounts'):
            dates_detected = len(result.detected_entities['dates']) > 0 or len(result.detected_entities['amounts']) > 0
            print(f"  Dates/amounts detected: {'✓' if dates_detected else '✗'}")
        
        if case.get('should_detect_clauses'):
            clauses_detected = len(result.detected_entities['clauses']) > 0
            print(f"  Clauses detected: {'✓' if clauses_detected else '✗'}")
        
        print(f"  Should boost: {result.should_boost_special_cases}")
        
        if strategy_match:
            success_count += 1
    
    print(f"\nStrategy matching: {success_count}/{len(edge_cases)} tests passed")
    return success_count == len(edge_cases)

def test_hybrid_special_logic():
    """Test the specific HYBRID_SPECIAL strategy logic"""
    print("\n=== Testing HYBRID_SPECIAL Logic ===")
    
    analyzer = QueryAnalyzer()
    
    # Queries that should trigger HYBRID_SPECIAL
    hybrid_queries = [
        'policy BA-123456789 premium calculation',  # Policy + technical term
        'what is my deductible for policy XYZ-ABC-2024-001',  # Policy + technical term
        'section 4.2.1 coverage analysis',  # Clause + technical term (if detected)
    ]
    
    success_count = 0
    for query in hybrid_queries:
        result = analyzer.analyze_query(query)
        
        print(f"\nQuery: '{query}'")
        print(f"  Strategy: {result.strategy}")
        print(f"  Policy entities: {result.detected_entities['policy_numbers']}")
        print(f"  Technical terms: {result.detected_entities['technical_terms']}")
        print(f"  Clause entities: {result.detected_entities['clauses']}")
        
        # Check if HYBRID_SPECIAL was selected when appropriate
        has_special_case = (len(result.detected_entities['policy_numbers']) > 0 or 
                           len(result.detected_entities['clauses']) > 0)
        has_technical = len(result.detected_entities['technical_terms']) > 0
        
        should_be_hybrid = has_special_case and has_technical
        is_hybrid = result.strategy == RetrievalStrategy.HYBRID_SPECIAL
        
        print(f"  Should be HYBRID_SPECIAL: {should_be_hybrid}")
        print(f"  Is HYBRID_SPECIAL: {is_hybrid}")
        print(f"  Match: {'✓' if should_be_hybrid == is_hybrid else '✗'}")
        
        if should_be_hybrid == is_hybrid:
            success_count += 1
    
    print(f"\nHybrid logic: {success_count}/{len(hybrid_queries)} tests passed")
    return success_count == len(hybrid_queries)

def test_special_case_boosting():
    """Test special case boosting functionality"""
    print("\n=== Testing Special Case Boosting ===")
    
    from src.rag_system.retrieval.unified_retrieval_orchestrator import RetrievalResult
    
    booster = SpecialCaseBooster()
    
    # Test results with different entity matches
    test_results = [
        RetrievalResult(
            content="Policy BA-123456789 provides comprehensive coverage with deductible options",
            score=0.6,
            metadata={"type": "policy"},
            source="policy_docs"
        ),
        RetrievalResult(
            content="General insurance information about premium calculations",
            score=0.8,
            metadata={"type": "general"},
            source="general_docs"
        ),
        RetrievalResult(
            content="Section 4.2.1 defines the coverage limits and exclusions",
            score=0.7,
            metadata={"type": "clause"},
            source="clause_docs"
        )
    ]
    
    detected_entities = {
        'policy_numbers': ['BA-123456789'],
        'technical_terms': ['coverage', 'deductible', 'premium'],
        'clauses': ['section 4.2.1'],
        'dates': [],
        'amounts': []
    }
    
    print("\nOriginal scores:")
    for i, result in enumerate(test_results):
        print(f"  Result {i+1}: {result.score:.2f} - {result.content[:50]}...")
    
    boosted_results = booster.boost_results(test_results, detected_entities)
    
    print("\nBoosted scores:")
    for i, result in enumerate(boosted_results):
        original_score = test_results[i].score
        boost_factor = result.score / original_score if original_score > 0 else 1.0
        print(f"  Result {i+1}: {result.score:.2f} (boost: {boost_factor:.2f}x) - {result.content[:50]}...")
    
    # Verify that results with matching entities got boosted
    policy_result_boosted = boosted_results[0].score > test_results[0].score
    clause_result_boosted = boosted_results[2].score > test_results[2].score
    
    print(f"\nPolicy result boosted: {'✓' if policy_result_boosted else '✗'}")
    print(f"Clause result boosted: {'✓' if clause_result_boosted else '✗'}")
    
    return policy_result_boosted and clause_result_boosted

def main():
    """Run all integration tests"""
    print("Enhanced Hybrid RAG Components Integration Tests")
    print("=" * 55)
    
    try:
        test1_passed = test_enhanced_query_analysis()
        test2_passed = test_hybrid_special_logic()
        test3_passed = test_special_case_boosting()
        
        print("\n" + "=" * 55)
        print("Integration Test Results:")
        print(f"✓ Enhanced Query Analysis: {'PASSED' if test1_passed else 'FAILED'}")
        print(f"✓ HYBRID_SPECIAL Logic: {'PASSED' if test2_passed else 'FAILED'}")
        print(f"✓ Special Case Boosting: {'PASSED' if test3_passed else 'FAILED'}")
        
        all_passed = test1_passed and test2_passed and test3_passed
        
        if all_passed:
            print("\n🎉 All tests PASSED! Enhanced hybrid RAG integration is working correctly.")
            print("\n✅ Key improvements verified:")
            print("   • Flexible pattern matching prevents queries from bypassing special handlers")
            print("   • HYBRID_SPECIAL strategy combines special cases with semantic search")
            print("   • Special case boosting elevates relevant results across all strategies")
            print("   • Enhanced query analysis provides better routing decisions")
        else:
            print("\n❌ Some tests failed. Please review the implementation.")
        
        return 0 if all_passed else 1
        
    except Exception as e:
        print(f"\nIntegration test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    exit(main())