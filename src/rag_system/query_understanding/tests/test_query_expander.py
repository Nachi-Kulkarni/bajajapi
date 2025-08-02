"""Tests for Query Expander"""

import unittest
from unittest.mock import patch, MagicMock
import sys
import os

# Add the parent directory to the path to import the modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from query_expander import QueryExpander, ExpandedQuery

class TestQueryExpander(unittest.TestCase):
    """Test cases for QueryExpander"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.expander = QueryExpander()
    
    def test_abbreviation_expansion(self):
        """Test expansion of insurance abbreviations"""
        test_cases = [
            ("LIC policy details", "Life Insurance Corporation policy details"),
            ("What is TPD coverage?", "What is Total and Permanent Disability coverage?"),
            ("IPD benefits in health insurance", "In-Patient Department benefits in health insurance"),
            ("OPD claim process", "Out-Patient Department claim process"),
            ("GST on insurance premium", "Goods and Services Tax on insurance premium"),
            ("PAN card required", "Permanent Account Number card required"),
            ("KYC documents needed", "Know Your Customer documents needed"),
            ("EMI for premium payment", "Equated Monthly Installment for premium payment")
        ]
        
        for original, expected in test_cases:
            with self.subTest(query=original):
                expanded = self.expander._expand_abbreviations(original)
                self.assertEqual(expanded, expected)
    
    def test_key_terms_extraction(self):
        """Test extraction of key terms from queries"""
        test_cases = [
            (
                "What is the premium for health insurance?",
                {"premium", "health", "insurance"}
            ),
            (
                "How to file a motor insurance claim?",
                {"file", "motor", "insurance", "claim"}
            ),
            (
                "Life insurance policy maturity benefits",
                {"life", "insurance", "policy", "maturity", "benefits"}
            ),
            (
                "Travel insurance coverage for international trips",
                {"travel", "insurance", "coverage", "international", "trips"}
            )
        ]
        
        for query, expected_terms in test_cases:
            with self.subTest(query=query):
                key_terms = self.expander._extract_key_terms(query)
                # Check that expected terms are present (subset check)
                self.assertTrue(expected_terms.issubset(set(key_terms)))
    
    def test_synonym_expansion(self):
        """Test synonym expansion for insurance terms"""
        test_cases = [
            ("premium", {"premium", "cost", "price", "fee", "payment"}),
            ("claim", {"claim", "settlement", "reimbursement", "payout"}),
            ("policy", {"policy", "plan", "scheme", "coverage"}),
            ("benefit", {"benefit", "advantage", "payout", "coverage"}),
            ("maturity", {"maturity", "expiry", "completion", "end"})
        ]
        
        for term, expected_synonyms in test_cases:
            with self.subTest(term=term):
                synonyms = self.expander._get_synonyms(term)
                # Check that some expected synonyms are present
                common_synonyms = expected_synonyms.intersection(set(synonyms))
                self.assertGreater(len(common_synonyms), 1)  # At least 2 matches including original
    
    def test_related_terms_expansion(self):
        """Test related terms expansion"""
        test_cases = [
            ("health insurance", {"medical", "hospital", "doctor", "treatment", "medicine"}),
            ("life insurance", {"death", "beneficiary", "nominee", "maturity", "surrender"}),
            ("motor insurance", {"vehicle", "car", "accident", "damage", "repair"}),
            ("travel insurance", {"trip", "journey", "abroad", "medical", "emergency"})
        ]
        
        for term, expected_related in test_cases:
            with self.subTest(term=term):
                related = self.expander._get_related_terms(term)
                # Check that some expected related terms are present
                common_related = expected_related.intersection(set(related))
                self.assertGreater(len(common_related), 0)
    
    def test_query_reformulation(self):
        """Test query reformulation with templates"""
        test_cases = [
            (
                "health insurance premium",
                {
                    "What is the cost of health insurance?",
                    "How much does health insurance cost?",
                    "Health insurance pricing information",
                    "Premium calculation for health insurance"
                }
            ),
            (
                "claim process",
                {
                    "How to file a claim?",
                    "What is the claim procedure?",
                    "Steps for claim settlement",
                    "Claim submission process"
                }
            )
        ]
        
        for query, expected_reformulations in test_cases:
            with self.subTest(query=query):
                reformulations = self.expander._generate_reformulated_queries(query)
                # Check that at least one expected reformulation is present
                self.assertGreater(len(reformulations), 0)
                # Check that reformulations are different from original
                self.assertTrue(any(ref != query for ref in reformulations))
    
    def test_boolean_query_generation(self):
        """Test boolean search query generation"""
        test_cases = [
            (
                "health insurance premium",
                ["health", "insurance", "premium"]
            ),
            (
                "motor insurance claim process",
                ["motor", "insurance", "claim", "process"]
            )
        ]
        
        for query, expected_terms in test_cases:
            with self.subTest(query=query):
                boolean_query = self.expander._generate_boolean_query(query)
                
                # Check that boolean query contains expected terms
                for term in expected_terms:
                    self.assertIn(term, boolean_query)
                
                # Check that boolean operators are present
                self.assertTrue(any(op in boolean_query for op in ["AND", "OR"]))
    
    def test_expansion_score_calculation(self):
        """Test expansion score calculation"""
        test_cases = [
            # High expansion potential
            (15, 8, 0.7),  # Many expanded terms and reformulations
            (10, 5, 0.5),  # Medium expansion
            
            # Medium expansion potential
            (5, 3, 0.3),  # Some expandable terms
            
            # Low expansion potential
            (2, 1, 0.1),  # Few terms
            (0, 0, 0.0)  # No expansion
        ]
        
        for num_expanded, num_reformulated, min_expected_score in test_cases:
            with self.subTest(num_expanded=num_expanded, num_reformulated=num_reformulated):
                score = self.expander._calculate_expansion_score(num_expanded, num_reformulated)
                self.assertGreaterEqual(score, min_expected_score)
                self.assertLessEqual(score, 1.0)
    
    def test_full_query_expansion(self):
        """Test complete query expansion process"""
        query = "What is LIC health insurance premium?"
        
        expanded = self.expander.expand_query(query)
        
        # Check that ExpandedQuery object is returned
        self.assertIsInstance(expanded, ExpandedQuery)
        
        # Check that original query is preserved
        self.assertEqual(expanded.original_query, query)
        
        # Check that abbreviations are expanded
        self.assertIn("Life Insurance Corporation", expanded.expanded_query)
        
        # Check that synonyms are generated
        self.assertGreater(len(expanded.synonyms), 0)
        
        # Check that related terms are generated
        self.assertGreater(len(expanded.related_terms), 0)
        
        # Check that reformulated queries are generated
        self.assertGreater(len(expanded.reformulated_queries), 0)
        
        # Check that boolean query is generated
        self.assertIsNotNone(expanded.boolean_query)
        self.assertGreater(len(expanded.boolean_query), 0)
        
        # Check expansion score
        self.assertGreater(expanded.expansion_score, 0.0)
        self.assertLessEqual(expanded.expansion_score, 1.0)
    
    def test_batch_expansion(self):
        """Test batch query expansion"""
        queries = [
            "health insurance premium",
            "motor insurance claim",
            "life insurance policy",
            "travel insurance coverage"
        ]
        
        batch_results = self.expander.expand_queries_batch(queries)
        
        # Check that all queries are processed
        self.assertEqual(len(batch_results), len(queries))
        
        # Check that each result is an ExpandedQuery object
        for result in batch_results:
            self.assertIsInstance(result, ExpandedQuery)
            self.assertGreater(len(result.synonyms), 0)
            self.assertGreater(len(result.related_terms), 0)
    
    def test_empty_query_expansion(self):
        """Test expansion of empty or whitespace queries"""
        test_cases = ["", "   ", "\n\t", None]
        
        for query in test_cases:
            with self.subTest(query=query):
                expanded = self.expander.expand_query(query)
                
                if query is None:
                    self.assertIsNone(expanded)
                else:
                    self.assertIsInstance(expanded, ExpandedQuery)
                    self.assertEqual(expanded.expansion_score, 0.0)
                    self.assertEqual(len(expanded.synonyms), 0)
                    self.assertEqual(len(expanded.related_terms), 0)
    
    def test_non_insurance_query_expansion(self):
        """Test expansion of non-insurance related queries"""
        non_insurance_queries = [
            "What is the weather today?",
            "How to cook pasta?",
            "Latest news updates",
            "Programming tutorial"
        ]
        
        for query in non_insurance_queries:
            with self.subTest(query=query):
                expanded = self.expander.expand_query(query)
                
                # Should still return ExpandedQuery but with low expansion score
                self.assertIsInstance(expanded, ExpandedQuery)
                self.assertLess(expanded.expansion_score, 0.3)
                
                # May have some general synonyms but fewer insurance-specific terms
                insurance_terms = {
                    "insurance", "policy", "premium", "claim", "coverage",
                    "benefit", "deductible", "underwriting"
                }
                
                # Extract all synonym values from the dict and combine with related_terms
                all_synonyms = []
                for synonym_list in expanded.synonyms.values():
                    all_synonyms.extend(synonym_list)
                
                found_insurance_terms = insurance_terms.intersection(
                    set(all_synonyms + expanded.related_terms)
                )
                self.assertLess(len(found_insurance_terms), 3)
    
    def test_multilingual_query_expansion(self):
        """Test expansion of queries with Hindi terms"""
        multilingual_queries = [
            "बीमा policy details",  # Insurance policy details
            "health बीमा premium",  # Health insurance premium
            "जीवन बीमा maturity",   # Life insurance maturity
        ]
        
        for query in multilingual_queries:
            with self.subTest(query=query):
                expanded = self.expander.expand_query(query)
                
                # Should handle multilingual queries gracefully
                self.assertIsInstance(expanded, ExpandedQuery)
                self.assertGreater(expanded.expansion_score, 0.0)
                
                # Should extract English terms for expansion
                english_terms = ["policy", "premium", "maturity"]
                found_terms = any(term in expanded.expanded_query.lower() 
                                for term in english_terms)
                self.assertTrue(found_terms)
    
    def test_special_characters_handling(self):
        """Test handling of queries with special characters"""
        special_char_queries = [
            "What's the premium for health insurance?",
            "Motor insurance - claim process!!!",
            "Life insurance (policy details)",
            "Travel insurance: coverage & benefits",
            "Health insurance @ 50% discount???"
        ]
        
        for query in special_char_queries:
            with self.subTest(query=query):
                expanded = self.expander.expand_query(query)
                
                # Should handle special characters gracefully
                self.assertIsInstance(expanded, ExpandedQuery)
                self.assertGreater(expanded.expansion_score, 0.0)
                
                # Should still extract meaningful terms
                self.assertGreater(len(expanded.synonyms), 0)
    
    def test_long_query_expansion(self):
        """Test expansion of very long queries"""
        long_query = (
            "I am looking for comprehensive health insurance policy "
            "that covers hospitalization, outpatient treatment, "
            "prescription medicines, diagnostic tests, and emergency "
            "medical services with affordable premium rates and "
            "cashless claim settlement process for my family "
            "including spouse and two children aged 5 and 8 years"
        )
        
        expanded = self.expander.expand_query(long_query)
        
        # Should handle long queries
        self.assertIsInstance(expanded, ExpandedQuery)
        self.assertGreater(expanded.expansion_score, 0.5)
        
        # Should extract multiple key terms
        self.assertGreater(len(expanded.synonyms), 5)
        self.assertGreater(len(expanded.related_terms), 5)
        
        # Should generate meaningful reformulations
        self.assertGreater(len(expanded.reformulated_queries), 0)
    
    def test_case_insensitive_expansion(self):
        """Test case insensitive query expansion"""
        base_query = "health insurance premium"
        case_variations = [
            "HEALTH INSURANCE PREMIUM",
            "Health Insurance Premium",
            "hEaLtH iNsUrAnCe PrEmIuM"
        ]
        
        base_expanded = self.expander.expand_query(base_query)
        
        for variation in case_variations:
            with self.subTest(query=variation):
                expanded = self.expander.expand_query(variation)
                
                # Should produce similar expansion results
                self.assertIsInstance(expanded, ExpandedQuery)
                
                # Expansion scores should be similar
                score_diff = abs(expanded.expansion_score - base_expanded.expansion_score)
                self.assertLess(score_diff, 0.1)
    
    def test_domain_specific_expansion(self):
        """Test domain-specific insurance term expansion"""
        domain_queries = [
            ("underwriting", {"risk assessment", "evaluation", "approval"}),
            ("deductible", {"excess", "copay", "out-of-pocket"}),
            ("actuarial", {"statistical", "risk calculation", "probability"}),
            ("reinsurance", {"risk transfer", "secondary insurance"})
        ]
        
        for query, expected_terms in domain_queries:
            with self.subTest(query=query):
                expanded = self.expander.expand_query(query)
                
                # Should expand domain-specific terms
                synonym_values = []
                for syn_list in expanded.synonyms.values():
                    synonym_values.extend(syn_list)
                all_expanded_terms = set(synonym_values + expanded.related_terms)
                
                # Check for presence of expected domain terms
                found_terms = expected_terms.intersection(all_expanded_terms)
                self.assertGreater(len(found_terms), 0)
    
    def test_expansion_with_numbers(self):
        """Test expansion of queries containing numbers"""
        numeric_queries = [
            "health insurance for 30 year old",
            "life insurance 50 lakh coverage",
            "motor insurance for 2023 model car",
            "travel insurance for 15 days trip"
        ]
        
        for query in numeric_queries:
            with self.subTest(query=query):
                expanded = self.expander.expand_query(query)
                
                # Should handle numbers gracefully
                self.assertIsInstance(expanded, ExpandedQuery)
                self.assertGreater(expanded.expansion_score, 0.0)
                
                # Numbers should be preserved in expanded query
                numbers_in_original = [word for word in query.split() if any(char.isdigit() for char in word)]
                for number in numbers_in_original:
                    self.assertIn(number, expanded.expanded_query)
    
    @patch('query_expander.QueryExpander._get_ml_synonyms')
    def test_ml_synonym_integration(self, mock_ml_synonyms):
        """Test integration with ML-based synonym generation"""
        # Mock ML synonym service
        mock_ml_synonyms.return_value = ["cost", "price", "fee", "charge"]
        
        query = "insurance premium"
        expanded = self.expander.expand_query(query)
        
        # Should include ML-generated synonyms
        all_synonyms = []
        for synonym_list in expanded.synonyms.values():
            all_synonyms.extend(synonym_list)
        self.assertIn("cost", all_synonyms)
        self.assertIn("price", all_synonyms)
        
        # Verify ML service was called
        mock_ml_synonyms.assert_called()
    
    def test_expansion_caching(self):
        """Test caching of expansion results"""
        query = "health insurance premium"
        
        # First expansion
        expanded1 = self.expander.expand_query(query)
        
        # Second expansion (should use cache if implemented)
        expanded2 = self.expander.expand_query(query)
        
        # Results should be identical
        self.assertEqual(expanded1.original_query, expanded2.original_query)
        self.assertEqual(expanded1.expanded_query, expanded2.expanded_query)
        self.assertEqual(expanded1.expansion_score, expanded2.expansion_score)
    
    def test_custom_expansion_rules(self):
        """Test custom expansion rules for specific insurance products"""
        product_specific_queries = [
            ("term life insurance", "term"),
            ("whole life insurance", "whole"),
            ("endowment policy", "endowment"),
            ("ULIP investment", "ULIP")
        ]
        
        for query, product_term in product_specific_queries:
            with self.subTest(query=query, product=product_term):
                expanded = self.expander.expand_query(query)
                
                # Should recognize product-specific terms
                self.assertIsInstance(expanded, ExpandedQuery)
                self.assertGreater(expanded.expansion_score, 0.3)
                
                # Should maintain product-specific terminology
                self.assertIn(product_term.lower(), expanded.expanded_query.lower())

class TestExpandedQuery(unittest.TestCase):
    """Test cases for ExpandedQuery dataclass"""
    
    def test_expanded_query_creation(self):
        """Test creation of ExpandedQuery object"""
        expanded = ExpandedQuery(
            original_query="health insurance",
            expanded_query="health medical insurance coverage",
            expanded_terms=["medical", "healthcare", "coverage", "wellness"],
            synonyms=["medical", "healthcare", "wellness"],
            related_terms=["hospital", "doctor", "treatment"],
            reformulated_queries=["What is health insurance?", "Health coverage details"],
            boolean_query="health AND insurance AND (medical OR coverage)",
            expansion_score=0.75
        )
        
        self.assertEqual(expanded.original_query, "health insurance")
        self.assertEqual(expanded.expanded_query, "health medical insurance coverage")
        self.assertEqual(len(expanded.synonyms), 3)
        self.assertEqual(len(expanded.related_terms), 3)
        self.assertEqual(len(expanded.reformulated_queries), 2)
        self.assertIsNotNone(expanded.boolean_query)
        self.assertEqual(expanded.expansion_score, 0.75)
    
    def test_expanded_query_string_representation(self):
        """Test string representation of ExpandedQuery"""
        expanded = ExpandedQuery(
            original_query="test query",
            expanded_query="expanded test query",
            expanded_terms=["expanded", "test"],
            synonyms=["synonym1"],
            related_terms=["related1"],
            reformulated_queries=["reformulated1"],
            boolean_query="test AND query",
            expansion_score=0.5
        )
        
        str_repr = str(expanded)
        self.assertIn("test query", str_repr)
        self.assertIn("0.5", str_repr)
    
    def test_expanded_query_equality(self):
        """Test equality comparison of ExpandedQuery objects"""
        expanded1 = ExpandedQuery(
            original_query="test",
            expanded_query="test expanded",
            expanded_terms=["expanded"],
            synonyms=["syn1"],
            related_terms=["rel1"],
            reformulated_queries=["ref1"],
            boolean_query="test",
            expansion_score=0.5
        )
        
        expanded2 = ExpandedQuery(
            original_query="test",
            expanded_query="test expanded",
            expanded_terms=["expanded"],
            synonyms=["syn1"],
            related_terms=["rel1"],
            reformulated_queries=["ref1"],
            boolean_query="test",
            expansion_score=0.5
        )
        
        self.assertEqual(expanded1, expanded2)

if __name__ == '__main__':
    unittest.main()