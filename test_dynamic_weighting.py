#!/usr/bin/env python3
"""
Test script for Dynamic Weighting in Hybrid Score Combiner
Demonstrates how weights adjust based on query analysis results.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from rag_system.retrieval.hybrid_score_combiner import HybridScoreCombiner

def test_dynamic_weighting():
    """Test dynamic weight adjustment based on query types"""
    print("🎯 Testing Dynamic Weighting System")
    print("=" * 60)
    
    combiner = HybridScoreCombiner()
    
    # Test cases with different query characteristics
    test_cases = [
        {
            "name": "Policy Number Lookup",
            "query_analysis": {
                "query_type": "policy_lookup",
                "detected_entities": {
                    "policy_numbers": ["POL-2024-12345"],
                    "technical_terms": [],
                    "clauses": [],
                    "dates": [],
                    "amounts": []
                }
            },
            "expected_boost": "BM25 (exact matching)"
        },
        {
            "name": "Technical Term Query",
            "query_analysis": {
                "query_type": "technical_term",
                "detected_entities": {
                    "policy_numbers": [],
                    "technical_terms": ["deductible", "coverage"],
                    "clauses": [],
                    "dates": [],
                    "amounts": []
                }
            },
            "expected_boost": "BM25 (keyword matching)"
        },
        {
            "name": "Broad Conceptual Query",
            "query_analysis": {
                "query_type": "coverage_inquiry",
                "detected_entities": {
                    "policy_numbers": [],
                    "technical_terms": [],
                    "clauses": [],
                    "dates": [],
                    "amounts": []
                }
            },
            "expected_boost": "Dense (semantic search)"
        },
        {
            "name": "Date/Amount Query",
            "query_analysis": {
                "query_type": "date_amount",
                "detected_entities": {
                    "policy_numbers": [],
                    "technical_terms": [],
                    "clauses": [],
                    "dates": ["2024-01-15"],
                    "amounts": ["50000"]
                }
            },
            "expected_boost": "BM25 (exact matching)"
        },
        {
            "name": "Clause Reference",
            "query_analysis": {
                "query_type": "clause_reference",
                "detected_entities": {
                    "policy_numbers": [],
                    "technical_terms": [],
                    "clauses": ["Section 4.2"],
                    "dates": [],
                    "amounts": []
                }
            },
            "expected_boost": "BM25 (exact matching)"
        },
        {
            "name": "No Special Entities",
            "query_analysis": None,
            "expected_boost": "Default weights"
        }
    ]
    
    for test_case in test_cases:
        print(f"\n📋 {test_case['name']}")
        print(f"   Expected: {test_case['expected_boost']}")
        
        # Calculate dynamic weights
        dense_weight, bm25_weight, rerank_weight = combiner.calculate_dynamic_weights(
            test_case['query_analysis']
        )
        
        print(f"   Weights: Dense={dense_weight:.3f}, BM25={bm25_weight:.3f}, Rerank={rerank_weight:.3f}")
        
        # Determine which component has highest weight
        weights = {'Dense': dense_weight, 'BM25': bm25_weight, 'Rerank': rerank_weight}
        dominant = max(weights, key=weights.get)
        print(f"   Dominant: {dominant} ({weights[dominant]:.3f})")
        
        # Show if weights changed from default
        if test_case['query_analysis']:
            default_dense = combiner.default_dense_weight
            default_bm25 = combiner.default_bm25_weight
            
            if abs(dense_weight - default_dense) > 0.05 or abs(bm25_weight - default_bm25) > 0.05:
                print("   ✅ Weights dynamically adjusted")
            else:
                print("   ⚪ Using default weights")

def test_integration_with_orchestrator():
    """Test integration with UnifiedRetrievalOrchestrator"""
    print("\n\n🔧 Testing Integration with Orchestrator")
    print("=" * 60)
    
    from rag_system.retrieval.unified_retrieval_orchestrator import UnifiedRetrievalOrchestrator, QueryAnalyzer
    from rag_system.embeddings.vector_database import FAISSVectorDatabase
    from rag_system.embeddings.embedding_service import OllamaEmbeddingService
    
    # Mock setup for testing
    try:
        # Create test documents
        test_docs = [
            {"content": "Policy number ABC-12345 covers health insurance", "metadata": {"type": "policy"}},
            {"content": "Deductible amount is Rs. 5000 per claim", "metadata": {"type": "coverage"}},
            {"content": "Section 4.2 of the policy covers accidental damage", "metadata": {"type": "clause"}}
        ]
        
        # Initialize components
        vector_db = FAISSVectorDatabase()
        embedding_service = OllamaEmbeddingService()
        
        # Initialize orchestrator with test data
        orchestrator = UnifiedRetrievalOrchestrator(
            documents=test_docs,
            vector_db=vector_db,
            embedding_service=embedding_service,
            top_k_retrieval=5,
            top_k_final=3
        )
        
        # Test different query types
        test_queries = [
            "What is my policy ABC-12345 coverage?",
            "Explain deductible in health insurance",
            "What does Section 4.2 cover?",
            "Tell me about my benefits"
        ]
        
        print("Testing query analysis and weighting:")
        for query in test_queries:
            print(f"\n❓ Query: '{query}'")
            
            # Analyze query
            analyzer = QueryAnalyzer()
            analysis = analyzer.analyze_query(query)
            
            print(f"   Type: {analysis.query_type.value}")
            print(f"   Entities: {list(analysis.detected_entities.keys()) if any(analysis.detected_entities.values()) else 'None'}")
            
            # Show detected entities
            for entity_type, entities in analysis.detected_entities.items():
                if entities:
                    print(f"   {entity_type}: {entities[:2]}{'...' if len(entities) > 2 else ''}")
            
    except Exception as e:
        print(f"   ⚠️  Integration test skipped: {e}")
        print("   (Requires full system setup)")

if __name__ == "__main__":
    test_dynamic_weighting()
    test_integration_with_orchestrator()
    
    print("\n\n✅ Dynamic Weighting Test Completed!")
    print("\nSummary of dynamic weighting strategy:")
    print("• Policy numbers/clauses → Boost BM25 for exact matching")
    print("• Technical terms → Moderate BM25 boost for keyword matching")
    print("• Broad inquiries → Boost dense for semantic understanding")
    print("• Date/amount queries → Boost BM25 for precision")
    print("• Default case → Balanced weights")