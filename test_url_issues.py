#!/usr/bin/env python3

import sys
from pathlib import Path
from urllib.parse import urlparse
import shutil

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from api.document_processor import DocumentProcessor
import logging

# Set up logging to see debug output
logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(name)s:%(message)s')

def test_problematic_urls():
    """Test URLs that should fail due to parsing issues"""
    print("=== Testing Problematic URLs ===")
    
    # Clear cache first
    cache_dir = Path("cache/documents")
    if cache_dir.exists():
        print(f"Clearing cache directory: {cache_dir}")
        shutil.rmtree(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
    
    processor = DocumentProcessor()
    
    # Test URLs that should expose the bugs
    test_cases = [
        {
            "url": "file://./dataset/dataset1.pdf",
            "expected_issue": "Should fail - './dataset/dataset1.pdf' path doesn't exist"
        },
        {
            "url": "file://localhost/dataset/dataset1.pdf", 
            "expected_issue": "Should fail - 'localhost/dataset/dataset1.pdf' path doesn't exist"
        },
        {
            "url": "file://nonexistent/dataset1.pdf",
            "expected_issue": "Should fail - 'nonexistent/dataset1.pdf' path doesn't exist"
        }
    ]
    
    for test_case in test_cases:
        url = test_case["url"]
        expected_issue = test_case["expected_issue"]
        
        print(f"\nTesting: {url}")
        print(f"Expected: {expected_issue}")
        
        # Show what the URL parsing logic produces
        parsed = urlparse(url)
        print(f"  Parsed - netloc: '{parsed.netloc}', path: '{parsed.path}'")
        
        # Simulate DocumentProcessor logic
        if parsed.netloc and not parsed.path.startswith('/'):
            url_path = '/' + parsed.netloc + parsed.path
        elif parsed.netloc and parsed.path.startswith('/'):
            url_path = '/' + parsed.netloc + parsed.path
        else:
            url_path = parsed.path
        print(f"  Constructed url_path: '{url_path}'")
        
        if url_path.startswith('/') and not (url_path.startswith('/Users/') or url_path.startswith('/home/')):
            clean_path = url_path[1:]
        else:
            clean_path = url_path
        print(f"  Final clean_path: '{clean_path}'")
        
        # Test actual processing
        try:
            content, metadata = processor.process_document_from_url(url)
            print(f"  UNEXPECTED SUCCESS: Content length: {len(content)}")
        except Exception as e:
            print(f"  EXPECTED ERROR: {e}")

def analyze_correct_vs_incorrect_formats():
    """Analyze the difference between correct and incorrect file:// URL formats"""
    print("\n=== Correct vs Incorrect URL Format Analysis ===")
    
    formats = [
        ("file://dataset/dataset1.pdf", "INCORRECT - netloc should be empty for relative paths"),
        ("file:///dataset/dataset1.pdf", "CORRECT - empty netloc, absolute path"),
        ("file:dataset/dataset1.pdf", "INCORRECT - missing //"),
        ("file:///Users/test/file.pdf", "CORRECT - absolute system path"),
        ("file://localhost/dataset/file.pdf", "INCORRECT - localhost should not be used for local files")
    ]
    
    for url, description in formats:
        parsed = urlparse(url)
        print(f"\nURL: {url}")
        print(f"Description: {description}")
        print(f"  scheme: '{parsed.scheme}', netloc: '{parsed.netloc}', path: '{parsed.path}'")

if __name__ == "__main__":
    analyze_correct_vs_incorrect_formats()
    test_problematic_urls()