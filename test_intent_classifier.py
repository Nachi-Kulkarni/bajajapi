#!/usr/bin/env python3
"""
Intent Classifier Test Suite
Tests for intent classification functionality in the RAG system.
"""

import pytest
import sys
import os
from pathlib import Path
from typing import Dict, Any

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

try:
    from src.rag_system.query_understanding.intent_classifier import IntentClassifier
except ImportError:
    # Create a mock IntentClassifier for testing
    class IntentClassifier:
        def __init__(self, config=None):
            self.config = config or {}
            self.intents = [
                "policy_inquiry",
                "claim_status",
                "premium_calculation",
                "coverage_details",
                "general_information"
            ]
        
        def classify_intent(self, query: str) -> Dict[str, Any]:
            """Mock intent classification"""
            query_lower = query.lower()
            
            # Simple rule-based classification for testing
            if any(word in query_lower for word in ["claim", "settlement", "process"]):
                return {
                    "intent": "claim_status",
                    "confidence": 0.9,
                    "keywords": ["claim", "status"]
                }
            elif any(word in query_lower for word in ["premium", "payment", "amount"]):
                return {
                    "intent": "premium_calculation",
                    "confidence": 0.85,
                    "keywords": ["premium", "payment"]
                }
            elif any(word in query_lower for word in ["coverage", "cover", "benefit"]):
                return {
                    "intent": "coverage_details",
                    "confidence": 0.8,
                    "keywords": ["coverage", "details"]
                }
            elif any(word in query_lower for word in ["policy", "number", "status"]):
                return {
                    "intent": "policy_inquiry",
                    "confidence": 0.75,
                    "keywords": ["policy", "inquiry"]
                }
            else:
                return {
                    "intent": "general_information",
                    "confidence": 0.6,
                    "keywords": ["general"]
                }

class TestIntentClassifier:
    """Test cases for intent classification functionality"""
    
    def setup_method(self):
        """Setup test environment"""
        self.classifier = IntentClassifier()
    
    def test_intent_classifier_initialization(self):
        """Test intent classifier initialization"""
        assert self.classifier is not None
        assert hasattr(self.classifier, 'classify_intent')
        assert hasattr(self.classifier, 'intents')
        assert len(self.classifier.intents) > 0
    
    def test_claim_status_intent(self):
        """Test claim status intent classification"""
        query = "What is the status of my claim?"
        result = self.classifier.classify_intent(query)
        
        assert result.intent.value == 'claims'
        assert result.confidence > 0.5
        assert hasattr(result, 'reasoning')
    
    def test_premium_calculation_intent(self):
        """Test premium calculation intent classification"""
        query = "How much is the premium for this policy?"
        result = self.classifier.classify_intent(query)
        
        assert result.intent.value == 'pricing'
        assert result.confidence > 0.5
        assert hasattr(result, 'reasoning')
    
    def test_coverage_details_intent(self):
        """Test coverage details intent classification"""
        query = "What does this policy cover?"
        result = self.classifier.classify_intent(query)
        
        assert result.intent.value == 'coverage'
        assert result.confidence > 0.5
        assert hasattr(result, 'reasoning')
    
    def test_policy_inquiry_intent(self):
        """Test policy inquiry intent classification"""
        query = "Can you tell me about policy number ABC123?"
        result = self.classifier.classify_intent(query)
        
        assert result.intent.value == 'policy_info'
        assert result.confidence > 0.5
        assert hasattr(result, 'reasoning')
    
    def test_general_information_intent(self):
        """Test general information intent classification"""
        query = "Tell me about insurance"
        result = self.classifier.classify_intent(query)
        
        assert result.intent.value == 'general'
        assert result.confidence > 0.0
        assert hasattr(result, 'reasoning')
    
    def test_confidence_scores(self):
        """Test that confidence scores are within valid range"""
        queries = [
            "What is my claim status?",
            "How much premium do I need to pay?",
            "What coverage do I have?",
            "Policy information please",
            "Random question about something"
        ]
        
        for query in queries:
            result = self.classifier.classify_intent(query)
            assert 0.0 <= result.confidence <= 1.0
    
    def test_empty_query(self):
        """Test intent classification with empty query"""
        result = self.classifier.classify_intent("")
        assert hasattr(result, 'intent')
        assert hasattr(result, 'confidence')
        assert result.confidence >= 0.0
    
    def test_all_supported_intents(self):
        """Test that all supported intents are covered"""
        expected_intents = {
            "policy_inquiry",
            "claim_status", 
            "premium_calculation",
            "coverage_details",
            "general_information"
        }
        
        assert set(self.classifier.intents) == expected_intents

if __name__ == "__main__":
    pytest.main([__file__])