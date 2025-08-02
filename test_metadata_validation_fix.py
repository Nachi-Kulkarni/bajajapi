#!/usr/bin/env python3
"""
Test script to verify the metadata validation fix
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

def test_metadata_validation_fix():
    """Test that metadata validation works with required fields"""
    try:
        from api.enhanced_rag_integration import EnhancedRAGIntegrationService
        
        print("🔧 Testing metadata validation fix...")
        
        # Create service
        service = EnhancedRAGIntegrationService(
            temp_documents_dir="debug_temp",
            vector_db_path="debug_vector_db",
            use_persistent_storage=False,
            enable_dynamic_vectorization=True
        )
        
        # Test case 1: Complete metadata (should work)
        print("\n✅ Test 1: Complete metadata with all required fields")
        complete_metadata = {
            'document_id': 'test_doc_001',
            'filename': 'test_health_policy.pdf',
            'document_type': 'uploaded_pdf',
            'source_url': 'test.pdf',
            'total_pages': 1,
            'file_size': 1000,
            'policy_type': 'health'
        }
        
        test_content = "This is a test health insurance policy document."
        doc_path = service._create_temporary_document(test_content, complete_metadata)
        result = service._vectorize_document(doc_path, complete_metadata)
        print(f"✅ Complete metadata test passed. Result: {result}")
        
        # Test case 2: Minimal metadata (should work with fallbacks)
        print("\n✅ Test 2: Minimal metadata with fallback handling")
        minimal_metadata = {
            'document_type': 'uploaded_pdf',
            'file_size': 500
        }
        
        doc_path2 = service._create_temporary_document(test_content, minimal_metadata)
        result2 = service._vectorize_document(doc_path2, minimal_metadata)
        print(f"✅ Minimal metadata test passed. Result: {result2}")
        
        # Test case 3: Direct metadata validation
        print("\n✅ Test 3: Direct metadata validation")
        from rag_system.metadata.metadata_schema import MetadataValidator
        
        validator = MetadataValidator()
        test_metadata = {
            'document_id': 'direct_test_001',
            'filename': 'direct_test.pdf',
            'policy_type': 'auto',
            'max_coverage': 100000.0,
            'region': 'india'
        }
        
        validated = validator.validate_metadata(test_metadata)
        print(f"✅ Direct validation passed. Policy type: {validated.policy_type}")
        
        print("\n🎉 All metadata validation tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_metadata_validation_fix()
    sys.exit(0 if success else 1)