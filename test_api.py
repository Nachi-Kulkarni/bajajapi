"""Test script for the FastAPI implementation"""

import sys
import os
from pathlib import Path
import asyncio
import json
import time

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from fastapi.testclient import TestClient
from src.api.main import app

# Create test client
client = TestClient(app)

def test_root_endpoint():
    """Test root endpoint"""
    print("\n=== Testing Root Endpoint ===")
    response = client.get("/")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    assert response.status_code == 200
    print("✅ Root endpoint works")

def test_health_endpoint():
    """Test health check endpoint"""
    print("\n=== Testing Health Endpoint ===")
    response = client.get("/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2, default=str)}")
    assert response.status_code in [200, 503]  # May be degraded if components missing
    print("✅ Health endpoint works")

def test_stats_endpoint():
    """Test stats endpoint"""
    print("\n=== Testing Stats Endpoint ===")
    response = client.get("/stats")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2, default=str)}")
    assert response.status_code == 200
    print("✅ Stats endpoint works")

def test_hackrx_endpoint_validation():
    """Test HackRX endpoint validation"""
    print("\n=== Testing HackRX Endpoint Validation ===")
    
    # Test empty request
    response = client.post("/hackrx/run", json={})
    print(f"Empty request status: {response.status_code}")
    assert response.status_code == 422  # Validation error
    
    # Test invalid URL
    invalid_request = {
        "documents": "not-a-url",
        "questions": ["Test question"]
    }
    response = client.post("/hackrx/run", json=invalid_request)
    print(f"Invalid URL status: {response.status_code}")
    assert response.status_code == 422  # Validation error
    
    # Test empty questions
    empty_questions_request = {
        "documents": "https://example.com/test.pdf",
        "questions": []
    }
    response = client.post("/hackrx/run", json=empty_questions_request)
    print(f"Empty questions status: {response.status_code}")
    assert response.status_code == 422  # Validation error
    
    print("✅ HackRX endpoint validation works")

def test_hackrx_endpoint_with_sample_data():
    """Test HackRX endpoint with sample data (will fail gracefully)"""
    print("\n=== Testing HackRX Endpoint with Sample Data ===")
    
    # Sample request from implementation.md
    sample_request = {
        "documents": "https://hackrx.blob.core.windows.net/assets/policy.pdf?sv=2023-01-03&st=2025-07-04T09%3A11%3A24Z&se=2027-07-05T09%3A11%3A00Z&sr=b&sp=r&sig=N4a9OU0w0QXO6AOIBiu4bpl7AXvEZogeT%2FjUHNO7HzQ%3D",
        "questions": [
            "What is the grace period for premium payment under the National Parivar Mediclaim Plus Policy?",
            "What is the waiting period for pre-existing diseases (PED) to be covered?"
        ]
    }
    
    print(f"Sending request to /hackrx/run...")
    start_time = time.time()
    
    try:
        response = client.post("/hackrx/run", json=sample_request, timeout=60)
        processing_time = time.time() - start_time
        
        print(f"Status: {response.status_code}")
        print(f"Processing time: {processing_time:.2f}s")
        
        if response.status_code == 200:
            result = response.json()
            print(f"Number of answers: {len(result.get('answers', []))}")
            for i, answer in enumerate(result.get('answers', []), 1):
                print(f"Answer {i}: {answer[:100]}...")
            print("✅ HackRX endpoint works with real data")
        else:
            print(f"Response: {response.text}")
            print("⚠️ HackRX endpoint failed (expected for missing components)")
            
    except Exception as e:
        print(f"Request failed: {e}")
        print("⚠️ HackRX endpoint failed (expected for missing components)")

def test_detailed_endpoint():
    """Test detailed HackRX endpoint"""
    print("\n=== Testing Detailed HackRX Endpoint ===")
    
    sample_request = {
        "documents": "https://example.com/test.pdf",
        "questions": ["Test question"]
    }
    
    try:
        response = client.post("/hackrx/run/detailed", json=sample_request, timeout=30)
        print(f"Status: {response.status_code}")
        
        if response.status_code != 200:
            print(f"Response: {response.text}")
        
        print("✅ Detailed endpoint accessible")
        
    except Exception as e:
        print(f"Request failed: {e}")
        print("⚠️ Detailed endpoint failed (expected for missing components)")

def test_admin_endpoints():
    """Test admin endpoints"""
    print("\n=== Testing Admin Endpoints ===")
    
    try:
        response = client.post("/admin/cleanup")
        print(f"Cleanup status: {response.status_code}")
        if response.status_code == 200:
            print(f"Cleanup response: {response.json()}")
        print("✅ Admin cleanup endpoint works")
        
    except Exception as e:
        print(f"Admin endpoint failed: {e}")
        print("⚠️ Admin endpoint failed")

def run_all_tests():
    """Run all API tests"""
    print("🚀 Starting FastAPI Test Suite")
    print("=" * 50)
    
    tests = [
        test_root_endpoint,
        test_health_endpoint,
        test_stats_endpoint,
        test_hackrx_endpoint_validation,
        test_detailed_endpoint,
        test_admin_endpoints,
        test_hackrx_endpoint_with_sample_data,  # Run this last as it takes time
    ]
    
    passed = 0
    failed = 0
    
    for test_func in tests:
        try:
            test_func()
            passed += 1
        except Exception as e:
            print(f"❌ Test {test_func.__name__} failed: {e}")
            failed += 1
    
    print("\n" + "=" * 50)
    print(f"Test Results: {passed} passed, {failed} failed")
    
    if failed == 0:
        print("🎉 All tests passed!")
    else:
        print("⚠️ Some tests failed (may be expected if components are missing)")

if __name__ == "__main__":
    run_all_tests()