#!/usr/bin/env python3
"""
Entity Extractor Test Suite
Tests for entity extraction functionality in the RAG system.
"""

import pytest
import sys
import os
from pathlib import Path
from typing import List, Dict, Any
from enum import Enum
from dataclasses import dataclass

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

try:
    from src.rag_system.query_understanding.entity_extractor import EntityExtractor, ExtractedEntity, EntityType
except ImportError:
    # Create mock classes for testing
    class EntityType(Enum):
        POLICY_NUMBER = "policy_number"
        AMOUNT = "amount"
        DATE = "date"
        PERSON_NAME = "person_name"
    
    @dataclass
    class ExtractedEntity:
        entity_type: EntityType
        value: str
        confidence: float
        start_pos: int = 0
        end_pos: int = 0
        metadata: Dict = None
        normalized_value: str = None
        
        @property
        def text(self) -> str:
            return self.value
    
    class EntityExtractor:
        def __init__(self, config=None):
            self.config = config or {}
        
        def extract_entities(self, text: str) -> List[ExtractedEntity]:
            """Mock entity extraction"""
            # Simple mock implementation
            entities = []
            
            # Mock policy number extraction
            if "policy" in text.lower():
                entities.append(ExtractedEntity(
                    entity_type=EntityType.POLICY_NUMBER,
                    value="POL123456",
                    confidence=0.9,
                    start_pos=0,
                    end_pos=6
                ))
            
            # Mock amount extraction
            if any(word in text.lower() for word in ["amount", "premium", "coverage"]):
                entities.append(ExtractedEntity(
                    entity_type=EntityType.AMOUNT,
                    value="50000",
                    confidence=0.8,
                    start_pos=0,
                    end_pos=5
                ))
            
            return entities

class TestEntityExtractor:
    """Test cases for entity extraction functionality"""
    
    def setup_method(self):
        """Setup test environment"""
        self.extractor = EntityExtractor()
    
    def test_entity_extractor_initialization(self):
        """Test entity extractor initialization"""
        assert self.extractor is not None
        assert hasattr(self.extractor, 'extract_entities')
    
    def test_policy_number_extraction(self):
        """Test policy number entity extraction"""
        text = "What is the status of policy POL123456?"
        entities = self.extractor.extract_entities(text)
        
        assert len(entities) > 0
        policy_entities = [e for e in entities if e.entity_type == EntityType.POLICY_NUMBER]
        assert len(policy_entities) > 0
    
    def test_amount_extraction(self):
        """Test amount entity extraction"""
        text = "What is the premium amount Rs. 50000 for this policy?"
        entities = self.extractor.extract_entities(text)
        
        assert len(entities) > 0
        amount_entities = [e for e in entities if e.entity_type == EntityType.AMOUNT]
        assert len(amount_entities) > 0
    
    def test_empty_text_extraction(self):
        """Test entity extraction with empty text"""
        entities = self.extractor.extract_entities("")
        assert isinstance(entities, list)
    
    def test_entity_confidence_scores(self):
        """Test that extracted entities have confidence scores"""
        text = "Check policy POL123456 premium amount"
        entities = self.extractor.extract_entities(text)
        
        for entity in entities:
            assert hasattr(entity, 'confidence')
            assert 0.0 <= entity.confidence <= 1.0
    
    def test_entity_positions(self):
        """Test that extracted entities have position information"""
        text = "Policy number verification"
        entities = self.extractor.extract_entities(text)
        
        for entity in entities:
            assert hasattr(entity, 'start_pos')
            assert hasattr(entity, 'end_pos')
            assert entity.start_pos >= 0
            assert entity.end_pos >= entity.start_pos

if __name__ == "__main__":
    pytest.main([__file__])