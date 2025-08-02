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

def test_url_parsing():
    """Test how urlparse handles different file:// URL formats"""
    test_urls = [
        "file://dataset/dataset1.pdf",
        "file:///dataset/dataset1.pdf", 
        "file://./dataset/dataset1.pdf",
        "file:///Users/test/dataset1.pdf",
        "file://localhost/dataset/dataset1.pdf"
    ]
    
    print("=== URL Parsing Analysis ===")
    for url in test_urls:
        parsed = urlparse(url)
        print(f"\nURL: {url}")
        print(f"  scheme: '{parsed.scheme}'")
        print(f"  netloc: '{parsed.netloc}'")
        print(f"  path: '{parsed.path}'")
        
        # Simulate the DocumentProcessor logic
        if parsed.netloc and not parsed.path.startswith('/'):
            url_path = '/' + parsed.netloc + parsed.path
        elif parsed.netloc and parsed.path.startswith('/'):
            url_path = '/' + parsed.netloc + parsed.path
        else:
            url_path = parsed.path
        print(f"  constructed url_path: '{url_path}'")
        
        # Show what the final path would be
        if url_path.startswith('/') and not (url_path.startswith('/Users/') or url_path.startswith('/home/')):
            clean_path = url_path[1:]
        else:
            clean_path = url_path
        print(f"  final clean_path: '{clean_path}'")

def test_path_resolution_with_cache_clear():
    """Test path resolution after clearing cache"""
    print("\n=== Path Resolution Test (Cache Cleared) ===")
    
    # Clear cache first
    cache_dir = Path("cache/documents")
    if cache_dir.exists():
        print(f"Clearing cache directory: {cache_dir}")
        shutil.rmtree(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
    
    processor = DocumentProcessor()
    
    test_urls = [
        "file://dataset/dataset1.pdf",
        "file:///dataset/dataset1.pdf",
        "file://./dataset/dataset1.pdf"
    ]
    
    for url in test_urls:
        print(f"\nTesting: {url}")
        try:
            content, metadata = processor.process_document_from_url(url)
            print(f"SUCCESS: Content length: {len(content)}")
        except Exception as e:
            print(f"ERROR: {e}")

def test_project_root_detection():
    """Test project root detection logic"""
    print("\n=== Project Root Detection Test ===")
    
    current_path = Path(__file__).resolve()
    project_root = None
    
    print(f"Starting from: {current_path}")
    
    # Walk up the directory tree to find the project root
    for parent in current_path.parents:
        print(f"Checking: {parent}")
        dataset_exists = (parent / 'dataset').exists()
        src_exists = (parent / 'src').exists()
        print(f"  dataset exists: {dataset_exists}")
        print(f"  src exists: {src_exists}")
        
        if dataset_exists and src_exists:
            project_root = parent
            print(f"  -> PROJECT ROOT FOUND: {project_root}")
            break
    
    if project_root is None:
        fallback_root = Path(__file__).parent.parent.parent
        print(f"No project root found, using fallback: {fallback_root}")
    
    # Test file resolution
    if project_root:
        test_file = project_root / "dataset" / "dataset1.pdf"
        print(f"\nTest file path: {test_file}")
        print(f"File exists: {test_file.exists()}")
        if test_file.parent.exists():
            print(f"Dataset directory contents: {list(test_file.parent.iterdir())}")

if __name__ == "__main__":
    test_url_parsing()
    test_project_root_detection()
    test_path_resolution_with_cache_clear()