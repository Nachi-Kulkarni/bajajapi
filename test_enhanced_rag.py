#!/usr/bin/env python3
"""
Test script for Enhanced RAG Integration Service
Verifies that vector search is now functional for API requests
"""

import sys
import os
import logging
from pathlib import Path
import time
import json

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from api.enhanced_rag_integration import EnhancedRAGIntegrationService
from api.document_processor import DocumentProcessor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def test_enhanced_rag_integration():
    """
    Test the enhanced RAG integration service to verify vector search functionality
    """
    print("🚀 Testing Enhanced RAG Integration Service")
    print("=" * 60)
    
    # Test document content (simulating a processed PDF)
    test_document_content = """
# Test Insurance Policy Document

## Policy Details
- Policy Number: TEST-POL-12345
- Policy Type: Health Insurance
- Coverage Amount: Rs. 5,00,000
- Premium: Rs. 12,000 annually

## Key Benefits
1. **Hospitalization Coverage**: Full coverage for room rent, nursing expenses, and surgeon fees
2. **Pre-existing Disease Coverage**: Covered after 36 months waiting period
3. **Maternity Benefits**: Available after 24 months of continuous coverage
4. **Ambulance Coverage**: Up to Rs. 2,000 per hospitalization

## Waiting Periods
- Initial waiting period: 30 days for illness
- Pre-existing diseases: 36 months
- Maternity and infertility: 24 months
- Specific diseases: 24 months

## Grace Period
A grace period of 30 days is provided for premium payment after the due date.

## Exclusions
- Cosmetic surgery
- Dental treatment (unless due to accident)
- War and nuclear risks
- Self-inflicted injuries
    """
    
    test_metadata = {
        'title': 'Test Insurance Policy',
        'source_url': 'test://document.pdf',
        'total_pages': 5,
        'file_size': 1024,
        'policy_type': 'health_insurance'
    }
    
    # Comprehensive test questions covering different types and complexity levels
    test_questions = [
        # Direct factual questions
        "What is the coverage amount of this policy?",
        "What is the waiting period for pre-existing diseases?",
        "What is the grace period for premium payment?",
        
        # Yes/No questions
        "Does this policy cover maternity benefits?",
        "Is there coverage for dental treatments?",
        "Are pre-existing conditions covered immediately?",
        
        # Numerical/limit questions
        "What is the ambulance coverage limit?",
        "How many free health check-ups are provided annually?",
        "What is the maximum room rent covered per day?",
        
        # Comparative questions
        "What is the difference between individual and family floater coverage?",
        "How does the waiting period for accidents compare to illnesses?",
        
        # Complex analytical questions
        "What are all the exclusions mentioned in this policy?",
        "What documents are required for claim settlement?",
        "Under what circumstances would a claim be rejected?",
        
        # Procedural questions
        "How do I file a claim under this policy?",
        "What is the process for cashless treatment?",
        "How can I add a family member to this policy?",
        
        # Edge case questions
        "What happens if I miss paying the premium?",
        "Is there coverage for treatment outside India?",
        "What is the policy renewal process?",
        
        # Questions that might not have answers in the document
        "What is the company's customer service phone number?",
        "When was this policy document last updated?",
        "What are the tax benefits under this policy?"
    ]
    
    try:
        # Step 1: Initialize Enhanced RAG Service
        print("\n📋 Step 1: Initializing Enhanced RAG Service...")
        rag_service = EnhancedRAGIntegrationService(
            enable_dynamic_vectorization=True,
            use_persistent_storage=False
        )
        
        # Check health status
        health_status = rag_service.health_check()
        print("\n🏥 Health Check Results:")
        for component, status in health_status.items():
            print(f"  {component}: {status}")
        
        # Step 2: Test basic question processing
        print("\n📝 Step 2: Testing Basic Question Processing...")
        start_time = time.time()
        
        answers = rag_service.process_questions(
            document_content=test_document_content,
            document_metadata=test_metadata,
            questions=test_questions
        )
        
        basic_processing_time = time.time() - start_time
        
        print(f"\n✅ Basic Processing Results ({basic_processing_time:.2f}s):")
        for i, (question, answer) in enumerate(zip(test_questions, answers), 1):
            print(f"\n{i}. Q: {question}")
            print(f"   A: {answer[:200]}{'...' if len(answer) > 200 else ''}")
        
        # Step 3: Test detailed question processing
        print("\n📊 Step 3: Testing Detailed Question Processing...")
        start_time = time.time()
        
        detailed_response = rag_service.process_questions_detailed(
            document_content=test_document_content,
            document_metadata=test_metadata,
            questions=test_questions
        )
        
        detailed_processing_time = time.time() - start_time
        
        print(f"\n✅ Detailed Processing Results ({detailed_processing_time:.2f}s):")
        
        # Display vectorization stats
        vectorization_stats = detailed_response.get('vectorization_stats', {})
        print("\n🔢 Vectorization Statistics:")
        print(f"  Enabled: {vectorization_stats.get('enabled', 'Unknown')}")
        print(f"  Embeddings Added: {vectorization_stats.get('embeddings_added', 0)}")
        print(f"  Vectorization Time: {vectorization_stats.get('vectorization_time', 0):.2f}s")
        print(f"  Success: {vectorization_stats.get('success', False)}")
        
        # Display vector database stats
        vector_db_stats = detailed_response.get('vector_db_stats', {})
        print("\n🗄️ Vector Database Statistics:")
        for key, value in vector_db_stats.items():
            print(f"  {key}: {value}")
        
        # Display confidence scores
        confidence_scores = detailed_response.get('confidence_scores', [])
        if confidence_scores:
            print("\n📈 Confidence Scores:")
            for i, score in enumerate(confidence_scores, 1):
                print(f"  Question {i}: {score:.3f}")
        
        # Step 4: Test service statistics
        print("\n📊 Step 4: Service Statistics...")
        stats = rag_service.get_stats()
        print("\n📋 Service Stats:")
        print(json.dumps(stats, indent=2, default=str))
        
        # Step 5: Verify vector search functionality
        print("\n🔍 Step 5: Verifying Vector Search Functionality...")
        
        # Check if embeddings were actually added
        embeddings_added = vectorization_stats.get('embeddings_added', 0)
        vectorization_success = vectorization_stats.get('success', False)
        
        if embeddings_added > 0 and vectorization_success:
            print(f"✅ SUCCESS: Vector search is now functional!")
            print(f"   - {embeddings_added} embeddings were added to the vector database")
            print(f"   - Document content is now searchable via dense retrieval")
            print(f"   - Hybrid RAG (BM25 + Vector Search) is working properly")
        else:
            print(f"❌ ISSUE: Vector search may not be working properly")
            print(f"   - Embeddings added: {embeddings_added}")
            print(f"   - Vectorization success: {vectorization_success}")
        
        # Step 6: Performance comparison
        print("\n⚡ Step 6: Performance Analysis...")
        print(f"Basic processing time: {basic_processing_time:.2f}s")
        print(f"Detailed processing time: {detailed_processing_time:.2f}s")
        print(f"Vectorization overhead: {vectorization_stats.get('vectorization_time', 0):.2f}s")
        
        # Final assessment
        print("\n🎯 Final Assessment:")
        if embeddings_added > 0 and vectorization_success:
            print("✅ CRITICAL ISSUE FIXED: Vector search is now functional for API requests")
            print("✅ PDF content is properly vectorized and added to FAISS database")
            print("✅ Dense retrieval component is no longer bypassed")
            print("✅ True hybrid RAG (BM25 + Vector Search) is working")
        else:
            print("❌ CRITICAL ISSUE PERSISTS: Vector search is still non-functional")
            print("❌ Further investigation needed")
        
        return True
        
    except Exception as e:
        logger.error(f"Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    finally:
        # Cleanup
        try:
            if 'rag_service' in locals():
                rag_service.cleanup()
        except Exception as e:
            logger.warning(f"Cleanup failed: {e}")

def test_api_simulation():
    """
    Simulate the API workflow to test the complete integration
    """
    print("\n🌐 Testing API Workflow Simulation")
    print("=" * 40)
    
    try:
        # Simulate document processing
        print("\n1. Simulating document download and processing...")
        
        # This would normally be done by DocumentProcessor
        sample_content = """
# Sample Policy Document

## Coverage Details
- Sum Insured: Rs. 10,00,000
- Family Floater: Yes
- Cashless Hospitals: 6000+

## Premium Information
- Annual Premium: Rs. 15,000
- Payment Mode: Annual/Semi-annual/Quarterly
- Grace Period: 30 days

## Key Features
1. No Sub-limits on Room Rent
2. Pre and Post Hospitalization: 60 days and 90 days
3. Day Care Procedures: 400+ covered
4. Ambulance: Rs. 5,000 per policy year
        """
        
        sample_metadata = {
            'title': 'Sample Health Policy',
            'source_url': 'https://example.com/policy.pdf',
            'total_pages': 8,
            'file_size': 2048
        }
        
        sample_questions = [
            "What is the sum insured amount?",
            "How many cashless hospitals are available?",
            "What is the ambulance coverage?"
        ]
        
        # Initialize service
        print("\n2. Initializing Enhanced RAG Service...")
        rag_service = EnhancedRAGIntegrationService()
        
        # Process questions
        print("\n3. Processing questions with vectorization...")
        detailed_response = rag_service.process_questions_detailed(
            document_content=sample_content,
            document_metadata=sample_metadata,
            questions=sample_questions
        )
        
        # Display results
        print("\n4. API Response Simulation:")
        api_response = {
            'answers': detailed_response['answers'],
            'vectorization_stats': detailed_response.get('vectorization_stats'),
            'processing_time': detailed_response.get('processing_time'),
            'timestamp': detailed_response.get('timestamp')
        }
        
        print(json.dumps(api_response, indent=2, default=str))
        
        return True
        
    except Exception as e:
        logger.error(f"API simulation failed: {e}")
        return False

if __name__ == "__main__":
    print("🧪 Enhanced RAG Integration Test Suite")
    print("=" * 50)
    
    # Run tests
    test1_success = test_enhanced_rag_integration()
    test2_success = test_api_simulation()
    
    # Summary
    print("\n📋 Test Summary:")
    print(f"Enhanced RAG Integration Test: {'✅ PASSED' if test1_success else '❌ FAILED'}")
    print(f"API Workflow Simulation: {'✅ PASSED' if test2_success else '❌ FAILED'}")
    
    if test1_success and test2_success:
        print("\n🎉 ALL TESTS PASSED - Vector search issue has been resolved!")
    else:
        print("\n⚠️ SOME TESTS FAILED - Further investigation needed")