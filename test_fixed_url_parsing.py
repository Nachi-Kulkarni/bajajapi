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

def test_fixed_url_parsing():
    """Test the fixed URL parsing logic"""
    print("=== Testing Fixed URL Parsing Logic ===")
    
    # Clear cache first
    cache_dir = Path("cache/documents")
    if cache_dir.exists():
        print(f"Clearing cache directory: {cache_dir}")
        shutil.rmtree(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
    
    processor = DocumentProcessor()
    
    # Test cases that should now work correctly
    test_cases = [
        {
            "url": "file://dataset/dataset1.pdf",
            "description": "Incorrect format but should work - netloc as path component",
            "should_succeed": True
        },
        {
            "url": "file:///dataset/dataset1.pdf", 
            "description": "Correct format - empty netloc, absolute path",
            "should_succeed": True
        },
        {
            "url": "file://localhost/dataset/dataset1.pdf",
            "description": "Localhost format - should ignore localhost and use path",
            "should_succeed": True
        },
        {
            "url": "file://./dataset/dataset1.pdf",
            "description": "Dot notation - should ignore dot and use path",
            "should_succeed": True
        },
        {
            "url": "file://nonexistent/dataset1.pdf",
            "description": "Non-existent path - should fail gracefully",
            "should_succeed": False
        }
    ]
    
    for i, test_case in enumerate(test_cases, 1):
        url = test_case["url"]
        description = test_case["description"]
        should_succeed = test_case["should_succeed"]
        
        print(f"\n{i}. Testing: {url}")
        print(f"   Description: {description}")
        print(f"   Expected: {'SUCCESS' if should_succeed else 'FAILURE'}")
        
        try:
            content, metadata = processor.process_document_from_url(url)
            if should_succeed:
                print(f"   ✅ SUCCESS: Content length: {len(content)}")
            else:
                print(f"   ❌ UNEXPECTED SUCCESS: Content length: {len(content)}")
        except Exception as e:
            if not should_succeed:
                print(f"   ✅ EXPECTED FAILURE: {e}")
            else:
                print(f"   ❌ UNEXPECTED FAILURE: {e}")

def simulate_url_parsing_logic():
    """Simulate the fixed URL parsing logic to show how it works"""
    print("\n=== URL Parsing Logic Simulation ===")
    
    test_urls = [
        "file://dataset/dataset1.pdf",
        "file:///dataset/dataset1.pdf",
        "file://localhost/dataset/dataset1.pdf",
        "file://./dataset/dataset1.pdf",
        "file:///Users/test/file.pdf",
        "file://nonexistent/file.pdf"
    ]
    
    for url in test_urls:
        print(f"\nURL: {url}")
        parsed = urlparse(url)
        print(f"  Parsed - scheme: '{parsed.scheme}', netloc: '{parsed.netloc}', path: '{parsed.path}'")
        
        # Apply the fixed logic
        if parsed.netloc:
            if parsed.netloc in ['localhost', '.']:
                url_path = parsed.path
                print(f"  -> Ignored netloc '{parsed.netloc}', using path: '{url_path}'")
            elif not parsed.path.startswith('/'):
                url_path = parsed.netloc + '/' + parsed.path if parsed.path else parsed.netloc
                print(f"  -> Combined netloc+path: '{url_path}'")
            else:
                url_path = parsed.netloc + parsed.path
                print(f"  -> Netloc as path component: '{url_path}'")
        else:
            url_path = parsed.path
            print(f"  -> Standard path: '{url_path}'")
        
        # Check if absolute system path
        is_absolute_system_path = (
            url_path.startswith('/Users/') or 
            url_path.startswith('/home/') or 
            url_path.startswith('/System/') or 
            url_path.startswith('/Applications/') or
            url_path.startswith('/opt/') or
            url_path.startswith('/var/') or
            url_path.startswith('/tmp/')
        )
        
        if is_absolute_system_path:
            final_path = url_path
            print(f"  -> Absolute system path: '{final_path}'")
        else:
            clean_path = url_path.lstrip('/')
            print(f"  -> Relative path (cleaned): '{clean_path}'")
            print(f"  -> Would resolve to: project_root/{clean_path}")

if __name__ == "__main__":
    simulate_url_parsing_logic()
    test_fixed_url_parsing()