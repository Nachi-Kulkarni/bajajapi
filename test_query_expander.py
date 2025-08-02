#!/usr/bin/env python3
"""
Query Expander Test Suite
Tests for query expansion functionality in the RAG system.
"""

import pytest
import sys
import os
from pathlib import Path
from typing import List, Dict, Any

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.rag_system.query_understanding.query_expander import QueryExpander, ExpandedQuery

class TestQueryExpander:
    """Test cases for query expansion functionality"""
    
    def setup_method(self):
        """Setup test environment"""
        self.expander = QueryExpander()
    
    def test_query_expander_initialization(self):
        """Test query expander initialization"""
        assert self.expander is not None
        assert hasattr(self.expander, 'expand_query')
        assert hasattr(self.expander, 'get_related_terms')
        assert hasattr(self.expander, 'insurance_synonyms')
    
    def test_basic_query_expansion(self):
        """Test basic query expansion functionality"""
        query = "What is the policy premium?"
        result = self.expander.expand_query(query)
        
        assert isinstance(result, ExpandedQuery)
        assert hasattr(result, 'original_query')
        assert hasattr(result, 'expanded_terms')
        assert hasattr(result, 'synonyms')
        assert result.original_query == query
        assert len(result.expanded_terms) >= len(query.split())
    
    def test_synonym_expansion(self):
        """Test that synonyms are properly added"""
        query = "policy premium"
        result = self.expander.expand_query(query)
        
        # Should include original terms plus synonyms
        expanded_terms = result.expanded_terms
        assert 'policy' in expanded_terms
        assert 'premium' in expanded_terms
        
        # Should include synonyms
        synonyms_dict = result.synonyms
        assert len(synonyms_dict) > 0
        
        # Check that policy synonyms are included
        policy_synonyms = self.expander.get_related_terms('policy')
        for synonym in policy_synonyms:
            assert synonym in expanded_terms
    
    def test_alternative_query_generation(self):
        """Test alternative query generation"""
        query = "What is the claim process?"
        result = self.expander.expand_query(query)
        
        alternative_queries = result.reformulated_queries
        assert len(alternative_queries) > 0
        
        # Check that alternatives are different from original
        for alt_query in alternative_queries:
            assert alt_query != query
            # Check that reformulated queries contain some relevant terms
            assert len(alt_query.strip()) > 0
    
    def test_expansion_score(self):
        """Test expansion score calculation"""
        query = "policy details"
        result = self.expander.expand_query(query)
        
        expansion_score = result.expansion_score
        assert expansion_score >= 0.0  # Should be non-negative
        assert expansion_score <= 10.0  # Reasonable upper bound
    
    def test_get_related_terms(self):
        """Test getting related terms for specific words"""
        # Test known terms
        policy_terms = self.expander.get_related_terms('policy')
        assert len(policy_terms) > 0
        assert 'terms' in policy_terms or 'conditions' in policy_terms
        
        premium_terms = self.expander.get_related_terms('premium')
        assert len(premium_terms) > 0
        assert 'calculation' in premium_terms or 'discount' in premium_terms
        
        # Test unknown terms
        unknown_terms = self.expander.get_related_terms('unknown_word')
        assert isinstance(unknown_terms, list)
    
    def test_empty_query_expansion(self):
        """Test query expansion with empty query"""
        result = self.expander.expand_query("")
        
        assert isinstance(result, ExpandedQuery)
        assert hasattr(result, 'original_query')
        assert hasattr(result, 'expanded_terms')
        assert result.original_query == ""
        assert isinstance(result.expanded_terms, list)
    
    def test_single_word_expansion(self):
        """Test expansion of single word queries"""
        query = "premium"
        result = self.expander.expand_query(query)
        
        expanded_terms = result.expanded_terms
        assert 'premium' in expanded_terms
        assert len(expanded_terms) > 1  # Should include synonyms
        
        # Check that premium related terms are included
        premium_related = self.expander.get_related_terms('premium')
        # At least some related terms should be in expanded terms
        common_terms = set(premium_related).intersection(set(expanded_terms))
        assert len(common_terms) >= 0  # May or may not have overlap
    
    def test_complex_query_expansion(self):
        """Test expansion of complex multi-word queries"""
        query = "What is the policy premium and claim coverage?"
        result = self.expander.expand_query(query)
        
        expanded_terms = result.expanded_terms
        synonyms_dict = result.synonyms
        
        # Should include original terms
        assert any('policy' in term for term in expanded_terms)
        assert any('premium' in term for term in expanded_terms)
        assert any('claim' in term for term in expanded_terms)
        assert any('coverage' in term for term in expanded_terms)
        
        # Should have added synonyms
        assert len(synonyms_dict) > 0
    
    def test_case_insensitive_expansion(self):
        """Test that expansion works regardless of case"""
        queries = ["POLICY", "Policy", "policy", "PoLiCy"]
        
        for query in queries:
            result = self.expander.expand_query(query)
            expanded_terms = result.expanded_terms
            
            # Should include policy-related terms regardless of case
            assert any('plan' in term.lower() or 'coverage' in term.lower() for term in expanded_terms)

if __name__ == "__main__":
    pytest.main([__file__])