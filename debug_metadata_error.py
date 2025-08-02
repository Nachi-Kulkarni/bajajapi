#!/usr/bin/env python3
"""
Debug script to reproduce the metadata validation error
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

try:
    from api.enhanced_rag_integration import EnhancedRAGIntegrationService
    
    print("Creating EnhancedRAGIntegrationService...")
    service = EnhancedRAGIntegrationService(
        temp_documents_dir="debug_temp",
        vector_db_path="debug_vector_db",
        use_persistent_storage=False,
        enable_dynamic_vectorization=True
    )
    
    print("Service created successfully")
    print(f"MetadataValidator type: {type(service.metadata_validator)}")
    print(f"MetadataValidator methods: {[m for m in dir(service.metadata_validator) if not m.startswith('__')]}")
    
    # Test the exact scenario that fails
    test_content = "This is a test health insurance policy document."
    test_metadata = {
        'document_id': 'test_doc_001',
        'filename': 'test_health_policy.pdf',
        'document_type': 'uploaded_pdf',
        'source_url': 'test.pdf',
        'total_pages': 1,
        'file_size': 1000,
        'policy_type': 'health'
    }
    
    print("\nTesting document creation and vectorization...")
    doc_path = service._create_temporary_document(test_content, test_metadata)
    print(f"Document created: {doc_path}")
    
    print("\nTesting vectorization (this is where the error occurs)...")
    result = service._vectorize_document(doc_path, test_metadata)
    print(f"Vectorization result: {result}")
    
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()