#!/usr/bin/env python3

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from api.document_processor import DocumentProcessor
import logging

# Set up logging to see debug output
logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(name)s:%(message)s')

def test_path_resolution():
    print("Testing path resolution for file://dataset/dataset1.pdf")
    
    processor = DocumentProcessor()
    
    try:
        # This should trigger the path resolution logic
        content, metadata = processor.process_document_from_url("file://dataset/dataset1.pdf")
        print("SUCCESS: Path resolution worked correctly!")
        print(f"Content length: {len(content)}")
        print(f"Metadata: {metadata}")
    except Exception as e:
        print(f"ERROR: {e}")

if __name__ == "__main__":
    test_path_resolution()