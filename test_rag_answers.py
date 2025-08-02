#!/usr/bin/env python3
"""
Simple test script to evaluate RAG system answers with diverse questions
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.api.enhanced_rag_integration import EnhancedRAGIntegrationService
import time

def main():
    # Test document content
    test_document_content = """
# HDFC ERGO "EASY HEALTH" Insurance Policy

## Policy Coverage Details
- **Sum Insured**: Rs. 5,00,000 (Individual) / Rs. 10,00,000 (Family Floater)
- **Policy Type**: Individual and Family Floater
- **Cashless Hospitals**: 6000+ network hospitals across India
- **Room Rent**: No sub-limits on room rent

## Waiting Periods
- **Pre-existing Diseases**: 48 months waiting period
- **Specific Diseases**: 24 months for diabetes, hypertension, heart disease
- **Accidents**: No waiting period (immediate coverage)

## Premium and Payment
- **Annual Premium**: Rs. 15,000 (Individual), Rs. 25,000 (Family)
- **Grace Period**: 30 days for premium payment
- **Payment Modes**: Annual, Semi-annual, Quarterly

## Key Benefits
1. **Maternity Coverage**: Available after 36 months waiting period
2. **Ambulance Coverage**: Rs. 5,000 per policy year
3. **Health Check-ups**: 1 free health check-up annually after 4 continuous years
4. **Day Care Procedures**: 400+ procedures covered
5. **Pre and Post Hospitalization**: 60 days pre, 90 days post

## Exclusions
- Cosmetic surgery
- Dental treatments (except due to accident)
- War and nuclear risks
- Self-inflicted injuries
- Treatment outside India (except emergency)

## Claim Process
1. Inform within 24 hours of hospitalization
2. Submit required documents within 30 days
3. Cashless: Pre-authorization required
4. Reimbursement: Submit bills within 30 days of discharge

## Policy Terms
- **Renewal**: Lifelong renewability
- **Entry Age**: 18-65 years
- **Coverage**: Worldwide emergency coverage up to Rs. 1,00,000
    """
    
    test_metadata = {
        'title': 'HDFC ERGO Easy Health Policy',
        'source_url': 'https://example.com/hdfc-policy.pdf',
        'total_pages': 15,
        'file_size': 2048
    }
    
    # Diverse test questions
    test_questions = [
        "What is the sum insured amount?",
        "What is the waiting period for pre-existing diseases?", 
        "Does this policy cover maternity benefits?",
        "What is the ambulance coverage limit?",
        "How many free health check-ups are provided annually?",
        "Are pre-existing conditions covered immediately?",
        "What documents are required for claim settlement?",
        "Is there coverage for dental treatments?",
        "What happens if I miss paying the premium?",
        "What is the company's customer service phone number?"
    ]
    
    print("🧪 Testing RAG System with Diverse Questions")
    print("=" * 50)
    
    try:
        # Initialize service
        print("\n📋 Initializing Enhanced RAG Service...")
        rag_service = EnhancedRAGIntegrationService(
            enable_dynamic_vectorization=True,
            use_persistent_storage=False
        )
        
        # Process questions
        print("\n🔍 Processing Questions...")
        start_time = time.time()
        
        answers = rag_service.process_questions(
            document_content=test_document_content,
            document_metadata=test_metadata,
            questions=test_questions
        )
        
        processing_time = time.time() - start_time
        
        # Display results
        print(f"\n✅ Results (Processing Time: {processing_time:.2f}s)")
        print("=" * 50)
        
        for i, (question, answer) in enumerate(zip(test_questions, answers), 1):
            print(f"\n{i}. Q: {question}")
            print(f"   A: {answer}")
            print("-" * 40)
        
        # Summary
        meaningful_answers = sum(1 for answer in answers if "don't have enough relevant information" not in answer)
        print(f"\n📊 Summary:")
        print(f"   Total Questions: {len(test_questions)}")
        print(f"   Meaningful Answers: {meaningful_answers}")
        print(f"   Success Rate: {meaningful_answers/len(test_questions)*100:.1f}%")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    finally:
        try:
            if 'rag_service' in locals():
                rag_service.cleanup()
        except Exception as e:
            print(f"⚠️ Cleanup warning: {e}")

if __name__ == "__main__":
    main()