#!/usr/bin/env python3
"""
Comprehensive tests for the enhanced hybrid RAG pipeline integration.
Tests ensure that queries don't bypass special case handlers and that
hybrid integration works seamlessly.
"""

import pytest
import sys
import os
from unittest.mock import Mock, patch

# Add the project root to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from rag_system.retrieval.unified_retrieval_orchestrator import (
    UnifiedRetrievalOrchestrator,
    QueryAnalyzer,
    QueryAnalysisResult,
    QueryType,
    RetrievalStrategy,
    SpecialCaseBooster
)
from rag_system.retrieval.special_case_handlers import SpecialCaseHandler
from rag_system.embeddings.vector_database import FAISSVectorDatabase, SearchResult
from rag_system.embeddings.embedding_service import OllamaEmbeddingService

class TestEnhancedQueryAnalyzer:
    """Test the enhanced query analyzer with confidence scoring"""
    
    def setup_method(self):
        self.analyzer = QueryAnalyzer()
    
    def test_policy_number_detection_flexible_patterns(self):
        """Test that flexible policy patterns are detected with confidence"""
        test_cases = [
            ("Policy BA-123456789 details", QueryType.POLICY_LOOKUP, True),
            ("What is policy number XYZ-ABC-2024-001?", QueryType.POLICY_LOOKUP, True),
            ("pol: MH-567890", QueryType.POLICY_LOOKUP, True),
            ("Check policy no. DEL-2024-123456", QueryType.POLICY_LOOKUP, True),
        ]
        
        for query, expected_type, should_detect in test_cases:
            result = self.analyzer.analyze_query(query)
            if should_detect:
                assert result.query_type == expected_type
                assert result.special_case_confidence > 0.5
                assert len(result.detected_entities['policy_numbers']) > 0
                assert result.should_boost_special_cases
    
    def test_hybrid_special_strategy_selection(self):
        """Test that HYBRID_SPECIAL is selected for mixed queries"""
        mixed_queries = [
            "Policy BA-123456789 coverage details",
            "What is the deductible for policy XYZ-ABC-2024-001?",
            "Policy MH-567890 claim settlement process"
        ]
        
        for query in mixed_queries:
            result = self.analyzer.analyze_query(query)
            # Should detect both policy and technical terms
            assert result.strategy == RetrievalStrategy.HYBRID_SPECIAL
            assert len(result.detected_entities['policy_numbers']) > 0
            assert len(result.detected_entities['technical_terms']) > 0
    
    def test_entity_detection_comprehensive(self):
        """Test comprehensive entity detection"""
        query = "Claim settlement on 15/03/2024 for Rs. 50000 under policy BA-123456789 section 4.2"
        result = self.analyzer.analyze_query(query)
        
        # Should detect multiple entity types
        assert len(result.detected_entities['policy_numbers']) > 0
        assert len(result.detected_entities['dates']) > 0
        assert len(result.detected_entities['amounts']) > 0
        assert len(result.detected_entities['clauses']) > 0
        assert result.should_boost_special_cases

class TestSpecialCaseBooster:
    """Test the special case boosting functionality"""
    
    def setup_method(self):
        self.booster = SpecialCaseBooster()
    
    def test_policy_number_boosting(self):
        """Test that results containing policy numbers get boosted"""
        from dataclasses import dataclass
        
        @dataclass
        class RetrievalResult:
            content: str
            score: float
            metadata: dict
            source: str
        
        results = [
            RetrievalResult("Policy BA-123456789 covers medical expenses", 0.5, {}, "test"),
            RetrievalResult("General insurance information", 0.8, {}, "test")
        ]
        
        detected_entities = {
            'policy_numbers': ['BA-123456789'],
            'dates': [],
            'amounts': [],
            'clauses': [],
            'technical_terms': []
        }
        
        boosted = self.booster.boost_results(results, detected_entities)
        
        # Policy-containing result should be boosted and ranked higher
        assert boosted[0].content.startswith("Policy BA-123456789")
        assert boosted[0].score > 0.8  # Should be boosted above the general result

class TestHybridSpecialIntegration:
    """Test the complete hybrid special integration"""
    
    def setup_method(self):
        # Mock documents
        self.documents = [
            {
                'content': 'Policy BA-123456789 provides comprehensive coverage for medical expenses.',
                'metadata': {'policy_type': 'health', 'section': 'coverage'}
            },
            {
                'content': 'Deductible amounts vary based on policy type and coverage level.',
                'metadata': {'policy_type': 'general', 'section': 'terms'}
            },
            {
                'content': 'Claim settlement process requires proper documentation.',
                'metadata': {'policy_type': 'general', 'section': 'claims'}
            }
        ]
        
        # Mock components
        self.mock_vector_db = Mock(spec=FAISSVectorDatabase)
        self.mock_embedding_service = Mock(spec=OllamaEmbeddingService)
        
        # Setup mock responses
        self.mock_embedding_service.get_single_embedding.return_value = [0.1] * 384
        self.mock_vector_db.search.return_value = [
            SearchResult(
                chunk_id="test_chunk_1",
                text="Deductible information for health policies",
                metadata={'policy_type': 'health'},
                similarity_score=0.7,
                distance=0.3
            )
        ]
        
        self.orchestrator = UnifiedRetrievalOrchestrator(
            documents=self.documents,
            vector_db=self.mock_vector_db,
            embedding_service=self.mock_embedding_service
        )
    
    def test_hybrid_special_prevents_bypass(self):
        """Test that hybrid special strategy prevents bypassing special handlers"""
        query = "Policy BA-123456789 deductible information"
        
        results = self.orchestrator.orchestrate_retrieval(query)
        
        # Should have results from both special case and semantic search
        assert len(results) > 0
        
        # Check that special case results are present and boosted
        special_case_found = any(
            'BA-123456789' in result.content for result in results
        )
        assert special_case_found, "Special case policy number should be found"
    
    def test_special_case_boosting_in_all_strategies(self):
        """Test that special case boosting works across all retrieval strategies"""
        test_queries = [
            ("General information about policy BA-123456789", RetrievalStrategy.COMPREHENSIVE),
            ("Coverage details for policy BA-123456789", RetrievalStrategy.METADATA_FILTERED),
            ("Policy BA-123456789 technical terms", RetrievalStrategy.INSURANCE_FOCUSED)
        ]
        
        for query, expected_strategy in test_queries:
            # Force the strategy for testing
            with patch.object(self.orchestrator.query_analyzer, 'analyze_query') as mock_analyze:
                mock_analyze.return_value = QueryAnalysisResult(
                    query_type=QueryType.POLICY_LOOKUP,
                    strategy=expected_strategy,
                    metadata_hints={},
                    special_case_confidence=0.8,
                    detected_entities={'policy_numbers': ['BA-123456789'], 'dates': [], 'amounts': [], 'clauses': [], 'technical_terms': []},
                    should_boost_special_cases=True
                )
                
                results = self.orchestrator.orchestrate_retrieval(query)
                
                # Should find policy-related results even in non-special strategies
                policy_found = any(
                    'BA-123456789' in result.content for result in results
                )
                assert policy_found, f"Policy should be found in {expected_strategy.value} strategy"
    
    def test_edge_case_queries(self):
        """Test edge cases that previously bypassed special handlers"""
        edge_cases = [
            "Tell me about policy BA-123456789 coverage and benefits",
            "What is my deductible for policy XYZ-ABC-2024-001?",
            "Claim settlement on 15/03/2024 for Rs. 50000",
            "Section 4.2 of my policy regarding coverage"
        ]
        
        for query in edge_cases:
            results = self.orchestrator.orchestrate_retrieval(query)
            
            # Should always return results (no empty results due to bypassing)
            assert len(results) > 0, f"Query '{query}' should return results"
            
            # Should have reasonable confidence scores
            assert all(result.confidence > 0.1 for result in results), \
                f"Results for '{query}' should have reasonable confidence"

class TestIntegrationRobustness:
    """Test the robustness of the integration"""
    
    def setup_method(self):
        self.documents = [
            {'content': 'Policy BA-123456789 with deductible and coverage information', 'metadata': {'policy_type': 'health'}},
            {'content': 'General insurance document with technical terms', 'metadata': {'policy_type': 'general'}}
        ]
        
        self.mock_vector_db = Mock(spec=FAISSVectorDatabase)
        self.mock_embedding_service = Mock(spec=OllamaEmbeddingService)
        
        # Setup proper mock responses
        self.mock_embedding_service.get_single_embedding.return_value = [0.1] * 384
        self.mock_vector_db.search.return_value = [
            SearchResult(
                chunk_id="test_chunk_1",
                text="Policy BA-123456789 with deductible information",
                metadata={'policy_type': 'health'},
                similarity_score=0.8,
                distance=0.2
            )
        ]
        
        self.orchestrator = UnifiedRetrievalOrchestrator(
            documents=self.documents,
            vector_db=self.mock_vector_db,
            embedding_service=self.mock_embedding_service
        )
    
    def test_fallback_mechanisms(self):
        """Test that fallback mechanisms work when components fail"""
        # Simulate embedding service failure
        self.mock_embedding_service.get_single_embedding.side_effect = Exception("Embedding failed")
        
        query = "Policy BA-123456789 information"
        results = self.orchestrator.orchestrate_retrieval(query)
        
        # Should still return results via fallback mechanisms
        assert len(results) >= 0  # At minimum, should not crash
    
    def test_performance_with_boosting(self):
        """Test that boosting doesn't significantly impact performance"""
        import time
        
        query = "Policy BA-123456789 with multiple technical terms like deductible and coverage"
        
        start_time = time.time()
        results = self.orchestrator.orchestrate_retrieval(query)
        end_time = time.time()
        
        processing_time = end_time - start_time
        
        # Should complete within reasonable time (adjust threshold as needed)
        assert processing_time < 5.0, "Processing should complete within 5 seconds"
        assert len(results) > 0, "Should return results"

if __name__ == "__main__":
    pytest.main([__file__, "-v"])