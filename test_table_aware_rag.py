"""
Test script for Table-Aware RAG Pipeline
Demonstrates enhanced accuracy for numerical queries using structured table data
"""
import sys
import os
from pathlib import Path
import json
import pandas as pd
import numpy as np
import logging

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from rag_system.pipeline.table_aware_rag_pipeline import TableAwareRAGPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_sample_table_data():
    """Create sample table data for testing"""
    
    # Sample health insurance plans table
    health_plans = pd.DataFrame({
        'Plan': ['Plan A', 'Plan B', 'Plan C', 'Plan D'],
        'Sum_Insured': [500000, 1000000, 2000000, 5000000],
        'Room_Rent_Limit': [5000, 7500, 10000, 25000],
        'Premium_Amount': [8500, 12000, 18000, 35000],
        'Deductible': [5000, 10000, 15000, 25000],
        'Coverage_Type': ['Basic', 'Standard', 'Premium', 'Premium Plus']
    })
    
    # Sample motor insurance table
    motor_plans = pd.DataFrame({
        'Plan': ['Third Party', 'Comprehensive Basic', 'Comprehensive Plus'],
        'IDV_Range': ['₹1-5 Lakh', '₹5-15 Lakh', '₹15-50 Lakh'],
        'Premium_Range': ['₹2000-5000', '₹8000-25000', '₹25000-80000'],
        'Coverage_Details': ['Third Party Only', 'Own Damage + TP', 'Comprehensive + Add-ons']
    })
    
    return {
        'health_plans': health_plans,
        'motor_plans': motor_plans
    }


def save_sample_data():
    """Save sample table data to JSON files"""
    
    output_dir = Path("parsed_outputs")
    output_dir.mkdir(exist_ok=True)
    
    sample_data = create_sample_table_data()
    
    # Save tables as JSON
    for name, df in sample_data.items():
        table_json = {
            'table_name': name,
            'columns': df.columns.tolist(),
            'data': df.to_dict('records'),
            'numerical_columns': df.select_dtypes(include=[np.number]).columns.tolist()
        }
        
        with open(output_dir / f"{name}_table.json", 'w') as f:
            json.dump(table_json, f, indent=2, default=str)
    
    # Create sample markdown documents
    sample_doc = """# Health Insurance Policy Document

## Overview
This document contains comprehensive health insurance coverage details.

## Coverage Plans
The following plans are available with detailed coverage information:

### Plan A
- **Sum Insured**: ₹5,00,000
- **Room Rent Limit**: ₹5,000 per day
- **Premium**: ₹8,500 annually
- **Coverage**: Basic health benefits

### Plan B  
- **Sum Insured**: ₹10,00,000
- **Room Rent Limit**: ₹7,500 per day
- **Premium**: ₹12,000 annually
- **Coverage**: Standard health benefits

### Plan C
- **Sum Insured**: ₹20,00,000
- **Room Rent Limit**: ₹10,000 per day
- **Premium**: ₹18,000 annually
- **Coverage**: Premium health benefits

## Additional Benefits
All plans include cashless hospitalization and pre/post hospitalization coverage.
"""

    with open(output_dir / "health_insurance_policy.md", 'w') as f:
        f.write(sample_doc)
    
    logger.info("✅ Sample data created successfully")


def test_numerical_queries():
    """Test the pipeline with various numerical queries"""
    
    # Initialize pipeline
    pipeline = TableAwareRAGPipeline(
        documents_dir="parsed_outputs",
        embedding_model="nomic-embed-text:latest",
        llm_model="gemini/gemini-2.0-flash-exp"
    )
    
    # Check if documents were loaded
    print(f"📊 Database stats: {pipeline.vector_db.get_stats()}")
    if pipeline.vector_db.get_stats()['total_embeddings'] == 0:
        print("⚠️ Warning: Database is empty - documents may not have been processed")
    
    # Test queries focusing on numerical data
    test_queries = [
        {
            "query": "What is the room rent limit for Plan A?",
            "expected": "₹5,000",
            "type": "room_rent_limit"
        },
        {
            "query": "How much is the sum insured for Plan B?",
            "expected": "₹10,00,000",
            "type": "sum_insured"
        },
        {
            "query": "What is the premium amount for Plan C?",
            "expected": "₹18,000",
            "type": "premium"
        },
        {
            "query": "What is the deductible for Plan A?",
            "expected": "₹5,000",
            "type": "deductible"
        },
        {
            "query": "Compare the room rent limits across all plans",
            "expected": "comparison",
            "type": "comparison"
        },
        {
            "query": "Which plan has the highest sum insured?",
            "expected": "Plan D",
            "type": "max_plan"
        }
    ]
    
    print("🧪 Testing Table-Aware RAG Pipeline")
    print("=" * 50)
    
    results = []
    
    for test_case in test_queries:
        print(f"\n🔍 Query: {test_case['query']}")
        print(f"🎯 Type: {test_case['type']}")
        
        try:
            response = pipeline.generate_with_tables(test_case['query'])
            
            print(f"✅ Answer: {response.answer}")
            print(f"📊 Confidence: {response.confidence:.2f}")
            print(f"📈 Table lookup performed: {response.table_lookup_performed}")
            print(f"⏱️ Processing time: {response.processing_time:.2f}s")
            
            if response.table_data_used:
                print(f"📋 Tables used: {len(response.table_data_used)}")
                for table_info in response.table_data_used:
                    print(f"   - Table: {table_info['table_id']}")
                    print(f"   - Result: {table_info['query_result']}")
            
            if response.citations:
                print(f"📚 Citations: {len(response.citations)}")
            
            # Store result
            results.append({
                'query': test_case['query'],
                'type': test_case['type'],
                'answer': response.answer,
                'confidence': response.confidence,
                'table_lookup': response.table_lookup_performed,
                'processing_time': response.processing_time,
                'numerical_detected': response.numerical_query_detected
            })
            
            print("-" * 40)
            
        except Exception as e:
            logger.error(f"Error testing query '{test_case['query']}': {e}")
            results.append({
                'query': test_case['query'],
                'type': test_case['type'],
                'error': str(e)
            })
    
    return results


def performance_comparison():
    """Compare performance with and without table-aware features"""
    
    print("\n⚡ Performance Comparison")
    print("=" * 50)
    
    # Test the same query with different approaches
    test_query = "What is the room rent limit for Plan A?"
    
    # This would require implementing a baseline pipeline for comparison
    # For now, we'll demonstrate the table-aware approach
    
    pipeline = TableAwareRAGPipeline()
    response = pipeline.generate_with_tables(test_query)
    
    print(f"Query: {test_query}")
    print(f"Table-aware approach:")
    print(f"  - Confidence: {response.confidence:.2f}")
    print(f"  - Table lookup: {response.table_lookup_performed}")
    print(f"  - Processing time: {response.processing_time:.2f}s")
    
    if response.table_data_used:
        print(f"  - Direct table access: ✓")
        for table_info in response.table_data_used:
            if table_info['query_result']['found']:
                print(f"  - Exact value found: {table_info['query_result']['value']}")
    
    return {
        'table_aware_confidence': response.confidence,
        'table_lookup_success': response.table_lookup_performed,
        'processing_time': response.processing_time,
        'exact_match_found': any(
            t['query_result']['found'] 
            for t in response.table_data_used
        ) if response.table_data_used else False
    }


def generate_report(results: list):
    """Generate a comprehensive test report"""
    
    print("\n📊 Test Report Summary")
    print("=" * 50)
    
    if not results:
        print("No test results available")
        return
    
    successful_tests = [r for r in results if 'error' not in r]
    failed_tests = [r for r in results if 'error' in r]
    
    print(f"Total tests: {len(results)}")
    print(f"Successful: {len(successful_tests)}")
    print(f"Failed: {len(failed_tests)}")
    
    if successful_tests:
        avg_confidence = sum(r['confidence'] for r in successful_tests) / len(successful_tests)
        avg_time = sum(r['processing_time'] for r in successful_tests) / len(successful_tests)
        
        print(f"Average confidence: {avg_confidence:.2f}")
        print(f"Average processing time: {avg_time:.2f}s")
        
        # Table usage statistics
        table_lookups = sum(1 for r in successful_tests if r['table_lookup'])
        numerical_detected = sum(1 for r in successful_tests if r['numerical_detected'])
        
        print(f"Table lookups performed: {table_lookups}")
        print(f"Numerical queries detected: {numerical_detected}")
    
    # Save detailed report
    report_path = Path("test_results.json")
    with open(report_path, 'w') as f:
        json.dump({
            'summary': {
                'total_tests': len(results),
                'successful': len(successful_tests),
                'failed': len(failed_tests),
                'average_confidence': avg_confidence if successful_tests else 0,
                'average_time': avg_time if successful_tests else 0
            },
            'detailed_results': results
        }, f, indent=2)
    
    print(f"📄 Detailed report saved to: {report_path}")


if __name__ == "__main__":
    print("🚀 Starting Table-Aware RAG Pipeline Tests")
    
    # Create sample data
    save_sample_data()
    
    # Run tests
    results = test_numerical_queries()
    
    # Performance comparison
    perf_results = performance_comparison()
    
    # Generate report
    generate_report(results)
    
    print("\n✅ All tests completed!")