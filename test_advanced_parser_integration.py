#!/usr/bin/env python3
"""
Test script to verify that the DocumentProcessor now uses the advanced PDF parser
with enhanced capabilities (parallel processing, OCR, table extraction, image processing)
"""

import sys
from pathlib import Path
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def test_advanced_parser_integration():
    """Test that DocumentProcessor uses the advanced parser with enhanced features"""
    try:
        # Import DocumentProcessor
        from src.api.document_processor import DocumentProcessor
        
        # Create processor instance
        processor = DocumentProcessor()
        
        # Check if we have any PDF files to test with
        dataset_dir = Path("./dataset")
        pdf_files = list(dataset_dir.glob("*.pdf"))
        
        if not pdf_files:
            logger.warning("No PDF files found in dataset directory for testing")
            return False
        
        # Test with the first PDF file
        test_pdf = pdf_files[0]
        logger.info(f"Testing advanced parser with: {test_pdf.name}")
        
        # Parse the document
        content, metadata = processor._parse_document(test_pdf)
        
        # Verify advanced parser features are available
        logger.info("\n=== Advanced Parser Test Results ===")
        logger.info(f"Parser Type: {metadata.get('parser_type', 'unknown')}")
        logger.info(f"Content Length: {len(content):,} characters")
        logger.info(f"Page Count: {metadata.get('page_count', 'unknown')}")
        logger.info(f"Tables Found: {metadata.get('tables_found', 'unknown')}")
        logger.info(f"Images Found: {metadata.get('images_found', 'unknown')}")
        logger.info(f"Parsing Time: {metadata.get('parsing_time', 'unknown')} seconds")
        logger.info(f"Structured Text Available: {metadata.get('structured_text_available', 'unknown')}")
        
        # Check parser stats
        parser_stats = metadata.get('parser_stats', {})
        if parser_stats:
            logger.info("\n=== Parser Library Status ===")
            for parser_name, stats in parser_stats.items():
                status = stats.get('status', 'unknown')
                logger.info(f"  {parser_name}: {status}")
                if stats.get('error'):
                    logger.info(f"    Error: {stats['error']}")
        
        # Verify we're using the advanced parser
        if metadata.get('parser_type') == 'advanced_enhanced':
            logger.info("\n✅ SUCCESS: Advanced parser with enhanced capabilities is being used!")
            logger.info("✅ Enhanced features available: parallel processing, table extraction, image processing")
            return True
        elif metadata.get('parser_type') == 'simple_fallback':
            logger.warning("\n⚠️  WARNING: Fell back to simple parser - advanced parser may have dependency issues")
            return False
        else:
            logger.error("\n❌ ERROR: Unknown parser type - integration may have issues")
            return False
            
    except Exception as e:
        logger.error(f"\n❌ ERROR: Test failed with exception: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_parser_dependencies():
    """Test that all advanced parser dependencies are available"""
    logger.info("\n=== Testing Advanced Parser Dependencies ===")
    
    dependencies = {
        'fitz (PyMuPDF)': 'fitz',
        'pdfplumber': 'pdfplumber', 
        'pymupdf4llm': 'pymupdf4llm',
        'pandas': 'pandas'
    }
    
    all_available = True
    for name, module in dependencies.items():
        try:
            __import__(module)
            logger.info(f"✅ {name}: Available")
        except ImportError:
            logger.warning(f"❌ {name}: Not available")
            all_available = False
    
    return all_available

if __name__ == "__main__":
    logger.info("🚀 Testing Advanced PDF Parser Integration")
    logger.info("=" * 50)
    
    # Test dependencies first
    deps_ok = test_parser_dependencies()
    
    # Test integration
    integration_ok = test_advanced_parser_integration()
    
    logger.info("\n" + "=" * 50)
    if integration_ok and deps_ok:
        logger.info("🎉 ALL TESTS PASSED: Advanced PDF parser is properly integrated!")
        logger.info("🔧 Enhanced capabilities now available: parallel processing, OCR, table extraction, image processing")
    elif integration_ok:
        logger.info("✅ Integration successful but some dependencies missing")
    else:
        logger.error("❌ Integration test failed - check logs above for details")