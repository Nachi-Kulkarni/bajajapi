#!/usr/bin/env python3
"""
Test script to verify MetadataValidator functionality
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

try:
    from rag_system.metadata.metadata_schema import MetadataValidator
    
    # Create validator instance
    validator = MetadataValidator()
    
    print("MetadataValidator instance created successfully")
    print(f"Available methods: {[method for method in dir(validator) if not method.startswith('_')]}")
    print(f"Has _normalize_metadata: {hasattr(validator, '_normalize_metadata')}")
    print(f"Has normalize_metadata: {hasattr(validator, 'normalize_metadata')}")
    print(f"Has validate_metadata: {hasattr(validator, 'validate_metadata')}")
    
    # Test with sample metadata
    test_metadata = {
        'document_id': 'test_doc_001',
        'filename': 'test.pdf',
        'policy_type': 'health'
    }
    
    print("\nTesting validate_metadata method...")
    result = validator.validate_metadata(test_metadata)
    print(f"Validation successful: {type(result)}")
    print(f"Result: {result}")
    
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()