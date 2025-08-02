#!/usr/bin/env python3

import sys
from pathlib import Path
import shutil

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from api.document_processor import DocumentProcessor
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(name)s:%(message)s')

def test_comprehensive_file_urls():
    """Comprehensive test of all file:// URL formats"""
    print("=== Comprehensive File:// URL Test ===")
    
    # Clear cache
    cache_dir = Path("cache/documents")
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
    
    processor = DocumentProcessor()
    
    test_cases = [
        # Valid cases that should work
        ("file://dataset/dataset1.pdf", True, "Malformed but common format"),
        ("file:///dataset/dataset1.pdf", True, "Correct RFC format"),
        ("file://localhost/dataset/dataset1.pdf", True, "Localhost format"),
        ("file://./dataset/dataset1.pdf", True, "Dot notation format"),
        
        # Invalid cases that should fail gracefully
        ("file://nonexistent/file.pdf", False, "Non-existent directory"),
        ("file://dataset/nonexistent.pdf", False, "Non-existent file"),
        ("file://dataset/dataset1.txt", False, "Non-PDF file"),
        
        # Edge cases
        ("file://dataset", False, "Directory without file"),
        ("file://dataset/", False, "Directory with trailing slash"),
    ]
    
    results = {"passed": 0, "failed": 0, "total": len(test_cases)}
    
    for i, (url, should_succeed, description) in enumerate(test_cases, 1):
        print(f"\n{i}. Testing: {url}")
        print(f"   Description: {description}")
        print(f"   Expected: {'SUCCESS' if should_succeed else 'FAILURE'}")
        
        try:
            content, metadata = processor.process_document_from_url(url)
            if should_succeed:
                print(f"   ✅ SUCCESS: Content length: {len(content)}")
                results["passed"] += 1
            else:
                print(f"   ❌ UNEXPECTED SUCCESS: Content length: {len(content)}")
                results["failed"] += 1
        except Exception as e:
            if not should_succeed:
                print(f"   ✅ EXPECTED FAILURE: {str(e)[:100]}...")
                results["passed"] += 1
            else:
                print(f"   ❌ UNEXPECTED FAILURE: {str(e)[:100]}...")
                results["failed"] += 1
    
    print(f"\n=== Test Summary ===")
    print(f"Total tests: {results['total']}")
    print(f"Passed: {results['passed']}")
    print(f"Failed: {results['failed']}")
    print(f"Success rate: {results['passed']/results['total']*100:.1f}%")
    
    if results["failed"] == 0:
        print("\n🎉 ALL TESTS PASSED! File:// URL resolution is working correctly.")
    else:
        print(f"\n⚠️  {results['failed']} tests failed. Review the issues above.")
    
    return results["failed"] == 0

if __name__ == "__main__":
    success = test_comprehensive_file_urls()
    sys.exit(0 if success else 1)