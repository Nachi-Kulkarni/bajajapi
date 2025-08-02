"""Tests for Intent Classifier"""

import unittest
from unittest.mock import patch, MagicMock
import sys
import os

# Add the parent directory to the path to import the modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from intent_classifier import IntentClassifier, InsuranceIntent, IntentResult

class TestIntentClassifier(unittest.TestCase):
    """Test cases for IntentClassifier"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.classifier = IntentClassifier()
    
    def test_policy_info_classification(self):
        """Test classification of policy information queries"""
        test_cases = [
            "What is my policy number?",
            "Show me my policy details",
            "I need information about my insurance policy",
            "Can you tell me about my coverage?",
            "What are the terms of my policy?",
            "मेरी पॉलिसी की जानकारी चाहिए",  # Hindi query
            "Policy status check"
        ]
        
        for query in test_cases:
            with self.subTest(query=query):
                result = self.classifier.classify_intent(query)
                self.assertEqual(result.intent, InsuranceIntent.POLICY_INFO)
                self.assertGreater(result.confidence, 0.0)
    
    def test_claims_classification(self):
        """Test classification of claims-related queries"""
        test_cases = [
            "I want to file a claim",
            "How to submit insurance claim?",
            "Claim status check",
            "My claim was rejected",
            "Settlement amount for my claim",
            "Reimbursement process",
            "दावा कैसे करें?",  # Hindi query
            "Claim form download"
        ]
        
        for query in test_cases:
            with self.subTest(query=query):
                result = self.classifier.classify_intent(query)
                self.assertEqual(result.intent, InsuranceIntent.CLAIMS)
                self.assertGreater(result.confidence, 0.0)
    
    def test_coverage_classification(self):
        """Test classification of coverage-related queries"""
        test_cases = [
            "What does my insurance cover?",
            "Coverage details for health insurance",
            "Is dental treatment covered?",
            "Coverage limits and exclusions",
            "What is not covered in my policy?",
            "Benefits under my plan",
            "कवरेज की जानकारी",  # Hindi query
            "Protection offered by policy"
        ]
        
        for query in test_cases:
            with self.subTest(query=query):
                result = self.classifier.classify_intent(query)
                self.assertEqual(result.intent, InsuranceIntent.COVERAGE)
                self.assertGreater(result.confidence, 0.0)
    
    def test_pricing_classification(self):
        """Test classification of pricing-related queries"""
        test_cases = [
            "How much is the premium?",
            "Insurance cost calculation",
            "Premium payment due date",
            "Pricing for health insurance",
            "Cost of life insurance",
            "Premium amount for my policy",
            "बीमा की कीमत क्या है?",  # Hindi query
            "Monthly payment amount"
        ]
        
        for query in test_cases:
            with self.subTest(query=query):
                result = self.classifier.classify_intent(query)
                self.assertEqual(result.intent, InsuranceIntent.PRICING)
                self.assertGreater(result.confidence, 0.0)
    
    def test_general_classification(self):
        """Test classification of general queries"""
        test_cases = [
            "Hello, how are you?",
            "What is insurance?",
            "Tell me about your company",
            "Random unrelated query",
            "Weather forecast",
            "How to cook pasta?"
        ]
        
        for query in test_cases:
            with self.subTest(query=query):
                result = self.classifier.classify_intent(query)
                self.assertEqual(result.intent, InsuranceIntent.GENERAL)
                # General queries might have lower confidence
                self.assertGreaterEqual(result.confidence, 0.0)
    
    def test_empty_query(self):
        """Test classification of empty or whitespace queries"""
        test_cases = ["", "   ", "\n\t", None]
        
        for query in test_cases:
            with self.subTest(query=query):
                result = self.classifier.classify_intent(query)
                self.assertEqual(result.intent, InsuranceIntent.GENERAL)
                self.assertEqual(result.confidence, 0.0)
    
    def test_confidence_scores(self):
        """Test that confidence scores are reasonable"""
        # High confidence cases
        high_confidence_queries = [
            "I want to file a claim for my car accident",
            "What is my policy premium amount?",
            "Show me my policy coverage details"
        ]
        
        for query in high_confidence_queries:
            with self.subTest(query=query):
                result = self.classifier.classify_intent(query)
                self.assertGreater(result.confidence, 0.5)
        
        # Lower confidence cases
        ambiguous_queries = [
            "Help me with insurance",
            "I have a question",
            "Information needed"
        ]
        
        for query in ambiguous_queries:
            with self.subTest(query=query):
                result = self.classifier.classify_intent(query)
                self.assertLessEqual(result.confidence, 0.7)
    
    def test_routing_strategy(self):
        """Test routing strategy suggestions"""
        test_cases = [
            ("What is my policy number?", InsuranceIntent.POLICY_INFO),
            ("I want to file a claim", InsuranceIntent.CLAIMS),
            ("What does my insurance cover?", InsuranceIntent.COVERAGE),
            ("How much is the premium?", InsuranceIntent.PRICING)
        ]
        
        for query, expected_intent in test_cases:
            with self.subTest(query=query, intent=expected_intent):
                result = self.classifier.classify_intent(query)
                strategy = self.classifier.get_routing_strategy(result.intent)
                
                self.assertIsInstance(strategy, dict)
                self.assertIn('primary_index', strategy)
                self.assertIn('filters', strategy)
                self.assertIn('boost_fields', strategy)
    
    def test_batch_classification(self):
        """Test batch classification of multiple queries"""
        queries = [
            "What is my policy number?",
            "I want to file a claim",
            "What does my insurance cover?",
            "How much is the premium?",
            "Random query"
        ]
        
        results = self.classifier.classify_batch(queries)
        
        self.assertEqual(len(results), len(queries))
        
        expected_intents = [
            InsuranceIntent.POLICY_INFO,
            InsuranceIntent.CLAIMS,
            InsuranceIntent.COVERAGE,
            InsuranceIntent.PRICING,
            InsuranceIntent.GENERAL
        ]
        
        for i, (result, expected) in enumerate(zip(results, expected_intents)):
            with self.subTest(query_index=i):
                self.assertEqual(result.intent, expected)
                self.assertIsInstance(result.confidence, float)
                self.assertGreaterEqual(result.confidence, 0.0)
                self.assertLessEqual(result.confidence, 1.0)
    
    def test_keyword_scoring(self):
        """Test keyword-based scoring"""
        # Test with query containing multiple keywords for same intent
        query = "I need to file a claim for settlement and reimbursement"
        result = self.classifier.classify_intent(query)
        
        self.assertEqual(result.intent, InsuranceIntent.CLAIMS)
        # Should have higher confidence due to multiple relevant keywords
        self.assertGreater(result.confidence, 0.6)
    
    def test_pattern_scoring(self):
        """Test pattern-based scoring"""
        # Test with queries matching specific patterns
        pattern_queries = [
            "Policy number ABC123456789",
            "Claim ID CLM2023001234",
            "Premium amount Rs. 15000",
            "Coverage limit $100,000"
        ]
        
        for query in pattern_queries:
            with self.subTest(query=query):
                result = self.classifier.classify_intent(query)
                # Pattern matches should contribute to confidence
                self.assertGreater(result.confidence, 0.0)
    
    def test_case_insensitive_classification(self):
        """Test that classification is case insensitive"""
        base_query = "what is my policy number"
        variations = [
            "WHAT IS MY POLICY NUMBER",
            "What Is My Policy Number",
            "wHaT iS mY pOlIcY nUmBeR"
        ]
        
        base_result = self.classifier.classify_intent(base_query)
        
        for variation in variations:
            with self.subTest(query=variation):
                result = self.classifier.classify_intent(variation)
                self.assertEqual(result.intent, base_result.intent)
                # Confidence might vary slightly due to preprocessing
                self.assertAlmostEqual(result.confidence, base_result.confidence, places=1)
    
    def test_multilingual_support(self):
        """Test basic multilingual support"""
        hindi_queries = [
            "मेरी पॉलिसी की जानकारी चाहिए",
            "दावा कैसे करें?",
            "कवरेज की जानकारी",
            "बीमा की कीमत क्या है?"
        ]
        
        for query in hindi_queries:
            with self.subTest(query=query):
                result = self.classifier.classify_intent(query)
                # Should classify to some intent (not necessarily correct without proper translation)
                self.assertIsInstance(result.intent, InsuranceIntent)
                self.assertGreaterEqual(result.confidence, 0.0)
    
    def test_special_characters_handling(self):
        """Test handling of special characters and punctuation"""
        queries_with_special_chars = [
            "What's my policy number???",
            "I want to file a claim!!!",
            "Coverage details... please help",
            "Premium cost: $500/month",
            "Policy #ABC123 - status check"
        ]
        
        for query in queries_with_special_chars:
            with self.subTest(query=query):
                result = self.classifier.classify_intent(query)
                # Should handle special characters gracefully
                self.assertIsInstance(result.intent, InsuranceIntent)
                self.assertGreaterEqual(result.confidence, 0.0)
    
    def test_long_query_handling(self):
        """Test handling of very long queries"""
        long_query = (
            "I have a very long question about my insurance policy and I need to know "
            "all the details about my coverage including what is covered and what is not "
            "covered and also I want to know about the premium amount and payment schedule "
            "and also about the claim process and how to file a claim if needed and what "
            "documents are required for claim submission and processing time and settlement "
            "amount calculation and also about policy renewal process and premium changes"
        )
        
        result = self.classifier.classify_intent(long_query)
        
        # Should still classify correctly despite length
        self.assertIn(result.intent, [InsuranceIntent.POLICY_INFO, InsuranceIntent.COVERAGE, InsuranceIntent.GENERAL])
        self.assertGreaterEqual(result.confidence, 0.0)
    
    def test_numeric_queries(self):
        """Test handling of purely numeric or alphanumeric queries"""
        numeric_queries = [
            "123456789",
            "ABC123XYZ",
            "2023",
            "15000"
        ]
        
        for query in numeric_queries:
            with self.subTest(query=query):
                result = self.classifier.classify_intent(query)
                # Should default to GENERAL for unclear numeric queries
                self.assertEqual(result.intent, InsuranceIntent.GENERAL)
    
    @patch('intent_classifier.IntentClassifier._load_ml_model')
    def test_ml_model_integration(self, mock_load_model):
        """Test ML model integration (mocked)"""
        # Mock ML model
        mock_model = MagicMock()
        mock_model.predict.return_value = [0]  # POLICY_INFO
        mock_model.predict_proba.return_value = [[0.1, 0.8, 0.05, 0.05, 0.0]]  # High confidence for POLICY_INFO
        mock_load_model.return_value = mock_model
        
        # Create classifier with ML model enabled
        classifier = IntentClassifier(use_ml_model=True, ml_model_path="dummy_path")
        
        result = classifier.classify_intent("What is my policy number?")
        
        # Should use ML model prediction
        self.assertEqual(result.intent, InsuranceIntent.POLICY_INFO)
        self.assertGreater(result.confidence, 0.7)
        mock_model.predict.assert_called_once()
        mock_model.predict_proba.assert_called_once()

class TestIntentResult(unittest.TestCase):
    """Test cases for IntentResult dataclass"""
    
    def test_intent_result_creation(self):
        """Test creation of IntentResult"""
        result = IntentResult(
            intent=InsuranceIntent.POLICY_INFO,
            confidence=0.85,
            reasoning="High keyword match"
        )
        
        self.assertEqual(result.intent, InsuranceIntent.POLICY_INFO)
        self.assertEqual(result.confidence, 0.85)
        self.assertEqual(result.reasoning, "High keyword match")
    
    def test_intent_result_string_representation(self):
        """Test string representation of IntentResult"""
        result = IntentResult(
            intent=InsuranceIntent.CLAIMS,
            confidence=0.75,
            reasoning="Test reasoning"
        )
        
        str_repr = str(result)
        self.assertIn("CLAIMS", str_repr)
        self.assertIn("0.75", str_repr)

if __name__ == '__main__':
    unittest.main()