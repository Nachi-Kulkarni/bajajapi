"""Tests for Entity Extractor"""

import unittest
from datetime import datetime, date
import sys
import os

# Add the parent directory to the path to import the modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from entity_extractor import EntityExtractor, ExtractedEntity, EntityType

class TestEntityExtractor(unittest.TestCase):
    """Test cases for EntityExtractor"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.extractor = EntityExtractor()
    
    def test_policy_number_extraction(self):
        """Test extraction of policy numbers"""
        test_cases = [
            ("My policy number is ABC123456789", "ABC123456789"),
            ("Policy: XYZ987654321", "XYZ987654321"),
            ("Policy number ABC-123-456", "ABC-123-456"),
            ("Policy ID: POL2023001234", "POL2023001234"),
            ("मेरा पॉलिसी नंबर ABC123456789 है", "ABC123456789"),  # Hindi text
            ("Check policy ABC123456789 status", "ABC123456789")
        ]
        
        for query, expected_policy in test_cases:
            with self.subTest(query=query):
                entities = self.extractor.extract_entities(query)
                policy_entities = [e for e in entities if e.entity_type == EntityType.POLICY_NUMBER]
                
                self.assertGreater(len(policy_entities), 0, f"No policy number found in: {query}")
                self.assertEqual(policy_entities[0].value, expected_policy)
                self.assertGreater(policy_entities[0].confidence, 0.8)
    
    def test_amount_extraction(self):
        """Test extraction of monetary amounts"""
        test_cases = [
            ("Premium is Rs. 15000", "15000", "INR"),
            ("Cost $500 per month", "500", "USD"),
            ("Amount: ₹25,000", "25000", "INR"),
            ("Settlement of 1,50,000 rupees", "150000", "INR"),
            ("Premium 15000 INR", "15000", "INR"),
            ("$1,000.50 coverage", "1000.50", "USD"),
            ("€750 premium", "750", "EUR")
        ]
        
        for query, expected_amount, expected_currency in test_cases:
            with self.subTest(query=query):
                entities = self.extractor.extract_entities(query)
                amount_entities = [e for e in entities if e.entity_type == EntityType.AMOUNT]
                
                self.assertGreater(len(amount_entities), 0, f"No amount found in: {query}")
                
                amount_entity = amount_entities[0]
                self.assertEqual(amount_entity.value, expected_amount)
                self.assertEqual(amount_entity.metadata.get('currency'), expected_currency)
                self.assertGreater(amount_entity.confidence, 0.7)
    
    def test_date_extraction(self):
        """Test extraction of dates"""
        test_cases = [
            ("Policy expires on 2024-12-31", "2024-12-31"),
            ("Due date: 15/03/2024", "15/03/2024"),
            ("Claim filed on March 15, 2024", "March 15, 2024"),
            ("Premium due 31st December 2024", "31st December 2024"),
            ("Renewal on 01-Jan-2025", "01-Jan-2025"),
            ("Policy started 2023/04/01", "2023/04/01")
        ]
        
        for query, expected_date in test_cases:
            with self.subTest(query=query):
                entities = self.extractor.extract_entities(query)
                date_entities = [e for e in entities if e.entity_type == EntityType.DATE]
                
                self.assertGreater(len(date_entities), 0, f"No date found in: {query}")
                self.assertEqual(date_entities[0].value, expected_date)
                self.assertGreater(date_entities[0].confidence, 0.6)
    
    def test_person_name_extraction(self):
        """Test extraction of person names"""
        test_cases = [
            ("Policy holder: John Smith", "John Smith"),
            ("Mr. Rajesh Kumar's policy", "Rajesh Kumar"),
            ("Claim by Ms. Priya Sharma", "Priya Sharma"),
            ("Dr. Amit Patel filed claim", "Amit Patel"),
            ("Mrs. Sarah Johnson's coverage", "Sarah Johnson"),
            ("Policy of Ravi Gupta", "Ravi Gupta")
        ]
        
        for query, expected_name in test_cases:
            with self.subTest(query=query):
                entities = self.extractor.extract_entities(query)
                name_entities = [e for e in entities if e.entity_type == EntityType.PERSON_NAME]
                
                self.assertGreater(len(name_entities), 0, f"No name found in: {query}")
                self.assertEqual(name_entities[0].value, expected_name)
                self.assertGreater(name_entities[0].confidence, 0.5)
    
    def test_coverage_type_extraction(self):
        """Test extraction of coverage types"""
        test_cases = [
            ("Health insurance coverage", "health insurance"),
            ("Life insurance policy", "life insurance"),
            ("Motor insurance claim", "motor insurance"),
            ("Travel insurance details", "travel insurance"),
            ("Home insurance premium", "home insurance"),
            ("Critical illness coverage", "critical illness"),
            ("Accidental death benefit", "accidental death")
        ]
        
        for query, expected_coverage in test_cases:
            with self.subTest(query=query):
                entities = self.extractor.extract_entities(query)
                coverage_entities = [e for e in entities if e.entity_type == EntityType.COVERAGE_TYPE]
                
                self.assertGreater(len(coverage_entities), 0, f"No coverage type found in: {query}")
                self.assertIn(expected_coverage.lower(), coverage_entities[0].value.lower())
                self.assertGreater(coverage_entities[0].confidence, 0.6)
    
    def test_claim_id_extraction(self):
        """Test extraction of claim IDs"""
        test_cases = [
            ("Claim ID: CLM2023001234", "CLM2023001234"),
            ("Claim number CLM-2023-5678", "CLM-2023-5678"),
            ("Reference: CLAIM123456", "CLAIM123456"),
            ("Claim ref CLM/2023/9999", "CLM/2023/9999"),
            ("Check claim CLM202300001 status", "CLM202300001")
        ]
        
        for query, expected_claim_id in test_cases:
            with self.subTest(query=query):
                entities = self.extractor.extract_entities(query)
                claim_entities = [e for e in entities if e.entity_type == EntityType.CLAIM_ID]
                
                self.assertGreater(len(claim_entities), 0, f"No claim ID found in: {query}")
                self.assertEqual(claim_entities[0].value, expected_claim_id)
                self.assertGreater(claim_entities[0].confidence, 0.8)
    
    def test_phone_number_extraction(self):
        """Test extraction of phone numbers"""
        test_cases = [
            ("Contact: +91-9876543210", "+91-9876543210"),
            ("Phone number 9876543210", "9876543210"),
            ("Call me at (555) 123-4567", "(555) 123-4567"),
            ("Mobile: +1-555-987-6543", "+1-555-987-6543"),
            ("Phone: 022-12345678", "022-12345678")
        ]
        
        for query, expected_phone in test_cases:
            with self.subTest(query=query):
                entities = self.extractor.extract_entities(query)
                phone_entities = [e for e in entities if e.entity_type == EntityType.PHONE_NUMBER]
                
                self.assertGreater(len(phone_entities), 0, f"No phone number found in: {query}")
                self.assertEqual(phone_entities[0].value, expected_phone)
                self.assertGreater(phone_entities[0].confidence, 0.7)
    
    def test_email_extraction(self):
        """Test extraction of email addresses"""
        test_cases = [
            ("Email: john.doe@example.com", "john.doe@example.com"),
            ("Contact me at user@domain.org", "user@domain.org"),
            ("Send details to customer.service@insurance.co.in", "customer.service@insurance.co.in"),
            ("My email is test_user123@gmail.com", "test_user123@gmail.com")
        ]
        
        for query, expected_email in test_cases:
            with self.subTest(query=query):
                entities = self.extractor.extract_entities(query)
                email_entities = [e for e in entities if e.entity_type == EntityType.EMAIL]
                
                self.assertGreater(len(email_entities), 0, f"No email found in: {query}")
                self.assertEqual(email_entities[0].value, expected_email)
                self.assertGreater(email_entities[0].confidence, 0.8)
    
    def test_multiple_entities_extraction(self):
        """Test extraction of multiple entities from single query"""
        query = (
            "Policy holder John Smith with policy number ABC123456789 "
            "has a claim CLM2023001234 for amount Rs. 50000 due on 2024-03-15. "
            "Contact: john@example.com, Phone: +91-9876543210"
        )
        
        entities = self.extractor.extract_entities(query)
        
        # Check that multiple entity types are extracted
        entity_types = {e.entity_type for e in entities}
        expected_types = {
            EntityType.PERSON_NAME,
            EntityType.POLICY_NUMBER,
            EntityType.CLAIM_ID,
            EntityType.AMOUNT,
            EntityType.DATE,
            EntityType.EMAIL,
            EntityType.PHONE_NUMBER
        }
        
        self.assertTrue(expected_types.issubset(entity_types))
        
        # Verify specific entities
        policy_entities = [e for e in entities if e.entity_type == EntityType.POLICY_NUMBER]
        self.assertEqual(policy_entities[0].value, "ABC123456789")
        
        amount_entities = [e for e in entities if e.entity_type == EntityType.AMOUNT]
        self.assertEqual(amount_entities[0].value, "50000")
        self.assertEqual(amount_entities[0].metadata.get('currency'), "INR")
    
    def test_entity_normalization(self):
        """Test entity normalization"""
        test_cases = [
            # Amount normalization
            ("Rs. 1,50,000", EntityType.AMOUNT, "150000"),
            ("$1,000.50", EntityType.AMOUNT, "1000.50"),
            
            # Phone number normalization
            ("+91-98765-43210", EntityType.PHONE_NUMBER, "+91-9876543210"),
            ("(555) 123-4567", EntityType.PHONE_NUMBER, "(555) 123-4567"),
            
            # Policy number normalization
            ("ABC-123-456", EntityType.POLICY_NUMBER, "ABC-123-456"),
            
            # Name normalization
            ("mr. john smith", EntityType.PERSON_NAME, "John Smith"),
            ("DR. AMIT PATEL", EntityType.PERSON_NAME, "Amit Patel")
        ]
        
        for entity_text, entity_type, expected_normalized in test_cases:
            with self.subTest(entity_text=entity_text, entity_type=entity_type):
                normalized = self.extractor._normalize_entity(entity_text, entity_type)
                self.assertEqual(normalized, expected_normalized)
    
    def test_overlapping_entities_handling(self):
        """Test handling of overlapping entities"""
        query = "Policy ABC123456789 premium Rs. 15000"
        entities = self.extractor.extract_entities(query)
        
        # Check that overlapping entities are handled properly
        positions = [(e.start_pos, e.end_pos) for e in entities if hasattr(e, 'start_pos')]
        
        # No two entities should have overlapping positions
        for i, (start1, end1) in enumerate(positions):
            for j, (start2, end2) in enumerate(positions[i+1:], i+1):
                overlap = not (end1 <= start2 or end2 <= start1)
                self.assertFalse(overlap, f"Overlapping entities found at positions {(start1, end1)} and {(start2, end2)}")
    
    def test_confidence_scoring(self):
        """Test confidence scoring for entities"""
        # High confidence cases
        high_confidence_queries = [
            ("Policy number ABC123456789", EntityType.POLICY_NUMBER),
            ("Amount Rs. 15000", EntityType.AMOUNT),
            ("Email: user@example.com", EntityType.EMAIL)
        ]
        
        for query, entity_type in high_confidence_queries:
            with self.subTest(query=query, entity_type=entity_type):
                entities = self.extractor.extract_entities(query)
                target_entities = [e for e in entities if e.entity_type == entity_type]
                
                self.assertGreater(len(target_entities), 0)
                self.assertGreater(target_entities[0].confidence, 0.7)
        
        # Lower confidence cases (ambiguous)
        ambiguous_queries = [
            ("John called about policy", EntityType.PERSON_NAME),
            ("Due in March", EntityType.DATE)
        ]
        
        for query, entity_type in ambiguous_queries:
            with self.subTest(query=query, entity_type=entity_type):
                entities = self.extractor.extract_entities(query)
                target_entities = [e for e in entities if e.entity_type == entity_type]
                
                if target_entities:  # May or may not be detected
                    self.assertLessEqual(target_entities[0].confidence, 0.8)
    
    def test_empty_query(self):
        """Test extraction from empty or whitespace queries"""
        test_cases = ["", "   ", "\n\t", None]
        
        for query in test_cases:
            with self.subTest(query=query):
                entities = self.extractor.extract_entities(query)
                self.assertEqual(len(entities), 0)
    
    def test_no_entities_query(self):
        """Test queries with no extractable entities"""
        queries_without_entities = [
            "Hello how are you",
            "What is insurance",
            "Help me please",
            "Thank you very much",
            "Good morning"
        ]
        
        for query in queries_without_entities:
            with self.subTest(query=query):
                entities = self.extractor.extract_entities(query)
                # Should return empty list or very low confidence entities
                high_confidence_entities = [e for e in entities if e.confidence > 0.5]
                self.assertEqual(len(high_confidence_entities), 0)
    
    def test_special_characters_handling(self):
        """Test handling of special characters in entities"""
        queries_with_special_chars = [
            "Policy: ABC-123/456@789",
            "Amount: $1,000.50 (USD)",
            "Email: user+tag@domain.co.uk",
            "Phone: +91-(98765)-43210",
            "Date: 31st Dec, 2024!!!"
        ]
        
        for query in queries_with_special_chars:
            with self.subTest(query=query):
                entities = self.extractor.extract_entities(query)
                # Should handle special characters gracefully
                self.assertGreaterEqual(len(entities), 0)
                
                for entity in entities:
                    self.assertIsInstance(entity.value, str)
                    self.assertGreater(len(entity.value), 0)
    
    def test_case_insensitive_extraction(self):
        """Test case insensitive entity extraction"""
        base_query = "policy number abc123456789"
        variations = [
            "POLICY NUMBER ABC123456789",
            "Policy Number Abc123456789",
            "pOlIcY nUmBeR aBc123456789"
        ]
        
        base_entities = self.extractor.extract_entities(base_query)
        base_policy = [e for e in base_entities if e.entity_type == EntityType.POLICY_NUMBER][0]
        
        for variation in variations:
            with self.subTest(query=variation):
                entities = self.extractor.extract_entities(variation)
                policy_entities = [e for e in entities if e.entity_type == EntityType.POLICY_NUMBER]
                
                self.assertGreater(len(policy_entities), 0)
                # Normalized values should be the same
                self.assertEqual(policy_entities[0].value.upper(), base_policy.value.upper())
    
    def test_batch_extraction(self):
        """Test batch entity extraction"""
        queries = [
            "Policy number ABC123456789",
            "Claim ID CLM2023001234",
            "Amount Rs. 15000",
            "Contact: user@example.com",
            "No entities here"
        ]
        
        batch_results = self.extractor.extract_entities_batch(queries)
        
        self.assertEqual(len(batch_results), len(queries))
        
        # First four queries should have entities
        for i in range(4):
            with self.subTest(query_index=i):
                self.assertGreater(len(batch_results[i]), 0)
        
        # Last query should have no high-confidence entities
        high_confidence_entities = [e for e in batch_results[4] if e.confidence > 0.5]
        self.assertEqual(len(high_confidence_entities), 0)
    
    def test_entity_metadata(self):
        """Test entity metadata extraction"""
        query = "Premium Rs. 15,000 due on 2024-03-15 for health insurance"
        entities = self.extractor.extract_entities(query)
        
        # Check amount entity metadata
        amount_entities = [e for e in entities if e.entity_type == EntityType.AMOUNT]
        if amount_entities:
            amount_entity = amount_entities[0]
            self.assertIn('currency', amount_entity.metadata)
            self.assertEqual(amount_entity.metadata['currency'], 'INR')
        
        # Check coverage type entity metadata
        coverage_entities = [e for e in entities if e.entity_type == EntityType.COVERAGE_TYPE]
        if coverage_entities:
            coverage_entity = coverage_entities[0]
            self.assertIn('category', coverage_entity.metadata)
    
    def test_entity_positions(self):
        """Test entity position tracking"""
        query = "Policy ABC123 amount Rs. 5000"
        entities = self.extractor.extract_entities(query)
        
        for entity in entities:
            if hasattr(entity, 'start_pos') and hasattr(entity, 'end_pos'):
                # Position should be valid
                self.assertGreaterEqual(entity.start_pos, 0)
                self.assertLessEqual(entity.end_pos, len(query))
                self.assertLess(entity.start_pos, entity.end_pos)
                
                # Extracted text should match entity value (approximately)
                extracted_text = query[entity.start_pos:entity.end_pos]
                self.assertIn(entity.value.replace('-', '').replace(' ', ''), 
                            extracted_text.replace('-', '').replace(' ', ''))

class TestExtractedEntity(unittest.TestCase):
    """Test cases for ExtractedEntity dataclass"""
    
    def test_entity_creation(self):
        """Test creation of ExtractedEntity"""
        entity = ExtractedEntity(
            entity_type=EntityType.POLICY_NUMBER,
            value="ABC123456789",
            confidence=0.95,
            start_pos=10,
            end_pos=22,
            metadata={'source': 'regex'}
        )
        
        self.assertEqual(entity.entity_type, EntityType.POLICY_NUMBER)
        self.assertEqual(entity.value, "ABC123456789")
        self.assertEqual(entity.confidence, 0.95)
        self.assertEqual(entity.start_pos, 10)
        self.assertEqual(entity.end_pos, 22)
        self.assertEqual(entity.metadata['source'], 'regex')
    
    def test_entity_string_representation(self):
        """Test string representation of ExtractedEntity"""
        entity = ExtractedEntity(
            entity_type=EntityType.AMOUNT,
            value="15000",
            confidence=0.85
        )
        
        str_repr = str(entity)
        self.assertIn("AMOUNT", str_repr)
        self.assertIn("15000", str_repr)
        self.assertIn("0.85", str_repr)

if __name__ == '__main__':
    unittest.main()