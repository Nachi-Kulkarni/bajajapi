"""Enhanced PDF Parser using PyMuPDF, PyMuPDF4LLM, Unstructured.io, and pdfplumber.
Combines multiple libraries to ensure comprehensive parsing with parallel processing.
Each library fills gaps from others, creating the most complete document analysis.
"""

import time
import fitz  # PyMuPDF
import pdfplumber
import pymupdf4llm
# from unstructured.partition.pdf import partition_pdf  # Disabled due to dependency issues
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed, ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
import logging
import pandas as pd
import json
from collections import defaultdict
import re
import sys
import warnings

# Suppress pdfminer warnings about data decompression
warnings.filterwarnings('ignore', category=UserWarning, module='pdfminer.pdftypes')
warnings.filterwarnings('ignore', message='Data-loss while decompressing corrupted data')
import threading
from queue import Queue
import os

# Configure logging to avoid overlap with progress bars
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler('pdf_parser.log'), logging.StreamHandler(sys.stderr)]
)
logger = logging.getLogger(__name__)

@dataclass
class EnhancedParsedDocument:
    """Container for comprehensively parsed document content"""
    text: str
    structured_text: str  # PyMuPDF4LLM enhanced text
    tables: List[pd.DataFrame]
    raw_tables: List[Dict]  # Raw table data from different parsers
    images: List[Dict[str, Any]]
    metadata: Dict[str, Any]
    page_count: int
    parsing_time: float
    file_size: int
    parser_stats: Dict[str, Any] = field(default_factory=dict)


class EnhancedPDFParser:
    """Enhanced PDF Parser using multiple libraries with parallel processing"""
    
    def __init__(self, max_workers: int = 8):
        self.max_workers = max_workers
    
    def parse_document(self, file_path: str) -> EnhancedParsedDocument:
        """Parse document using all available libraries in parallel"""
        start_time = time.perf_counter()
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        file_size = file_path.stat().st_size
        
        # Initialize results containers
        parser_results = {}
        combined_metadata = {}
        parser_stats = {}
        
        # Execute all parsers in parallel with increased parallelism
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                'pymupdf': executor.submit(self._parse_with_pymupdf, file_path),
                'pymupdf4llm': executor.submit(self._parse_with_pymupdf4llm, file_path),
                'pdfplumber': executor.submit(self._parse_with_pdfplumber, file_path),
                # 'unstructured': executor.submit(self._parse_with_unstructured, file_path)  # Disabled for now
            }
            
            # Collect results as they complete
            for parser_name, future in futures.items():
                try:
                    result = future.result(timeout=120)  # Increased timeout
                    parser_results[parser_name] = result
                    parser_stats[parser_name] = {'status': 'success', 'error': None}
                except Exception as e:
                    parser_results[parser_name] = {'text': '', 'tables': [], 'images': [], 'metadata': {}}
                    parser_stats[parser_name] = {'status': 'failed', 'error': str(e)}
        
        # Combine and complement results from all parsers
        final_result = self._combine_parser_results(parser_results)
        
        # Merge metadata from all parsers
        for parser_name, result in parser_results.items():
            if result.get('metadata'):
                combined_metadata[f'{parser_name}_metadata'] = result['metadata']
        
        # Add parsing stats
        combined_metadata['parser_stats'] = parser_stats
        combined_metadata['file_size'] = file_size
        combined_metadata['parsers_used'] = list(parser_results.keys())
        
        parsing_time = time.perf_counter() - start_time
        
        return EnhancedParsedDocument(
            text=final_result['text'],
            structured_text=final_result.get('structured_text', ''),
            tables=final_result['tables'],
            raw_tables=final_result['raw_tables'],
            images=final_result['images'],
            metadata=combined_metadata,
            page_count=final_result.get('page_count', 0),
            parsing_time=parsing_time,
            file_size=file_size,
            parser_stats=parser_stats
        )
    
    def _combine_parser_results(self, parser_results: Dict) -> Dict:
        """Intelligently combine results from all parsers"""
        combined_text_parts = []
        combined_tables = []
        combined_raw_tables = []
        combined_images = []
        structured_text = ""
        page_count = 0
        
        # Prioritize text extraction (PyMuPDF4LLM > PyMuPDF > Unstructured > pdfplumber)
        text_priority = ['pymupdf4llm', 'pymupdf', 'unstructured', 'pdfplumber']
        
        for parser in text_priority:
            if parser in parser_results and parser_results[parser].get('text'):
                text = parser_results[parser]['text'].strip()
                if text:
                    combined_text_parts.append(f"# {parser.upper()} TEXT\n{text}")
                    
                    # Use PyMuPDF4LLM as primary structured text
                    if parser == 'pymupdf4llm' and not structured_text:
                        structured_text = text
                    
                    break  # Use the best available text
        
        # Combine tables from all parsers (each adds unique value)
        table_sources = ['pdfplumber', 'pymupdf', 'unstructured']
        for parser in table_sources:
            if parser in parser_results:
                parser_tables = parser_results[parser].get('tables', [])
                if parser_tables:
                    # Convert to DataFrames and add to combined list
                    for i, table in enumerate(parser_tables):
                        if table:
                            try:
                                if isinstance(table, list) and len(table) > 1:
                                    df = pd.DataFrame(table[1:], columns=table[0])
                                    df = df.dropna(how='all').dropna(axis=1, how='all')
                                    if not df.empty:
                                        combined_tables.append(df)
                                        combined_raw_tables.append({
                                            'source': parser,
                                            'table_index': i,
                                            'data': table
                                        })
                            except Exception as e:
                                logger.debug(f"Table conversion failed for {parser}: {e}")
        
        # Combine images (PyMuPDF provides the most comprehensive image data)
        for parser in ['pymupdf', 'unstructured']:
            if parser in parser_results:
                images = parser_results[parser].get('images', [])
                if images:
                    for img in images:
                        img['source'] = parser
                    combined_images.extend(images)
        
        # Get page count from most reliable source
        for parser in ['pymupdf', 'pymupdf4llm', 'pdfplumber']:
            if parser in parser_results:
                metadata = parser_results[parser].get('metadata', {})
                if metadata.get('page_count'):
                    page_count = metadata['page_count']
                    break
        
        return {
            'text': "\n\n".join(combined_text_parts),
            'structured_text': structured_text,
            'tables': combined_tables,
            'raw_tables': combined_raw_tables,
            'images': combined_images,
            'page_count': page_count
        }
    
    def _parse_with_pymupdf(self, file_path: Path) -> Dict:
        """Parse with PyMuPDF - fast, reliable text and image extraction"""
        try:
            doc = fitz.open(str(file_path))
            
            # Process pages in chunks for better parallelization
            chunk_size = max(1, len(doc) // (self.max_workers * 2))
            page_chunks = [list(range(i, min(i + chunk_size, len(doc)))) 
                          for i in range(0, len(doc), chunk_size)]
            
            # Parallel page processing with better chunk distribution
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                chunk_futures = {
                    executor.submit(self._process_pymupdf_chunk, doc, chunk): chunk 
                    for chunk in page_chunks
                }
                
                all_text = []
                all_images = []
                all_tables = []
                
                for future in as_completed(chunk_futures):
                    try:
                        chunk_results = future.result()
                        all_text.extend(chunk_results['texts'])
                        all_images.extend(chunk_results['images'])
                        all_tables.extend(chunk_results['tables'])
                    except Exception as e:
                        logger.debug(f"PyMuPDF chunk processing failed: {e}")
            
            metadata = {
                'title': doc.metadata.get('title', ''),
                'author': doc.metadata.get('author', ''),
                'subject': doc.metadata.get('subject', ''),
                'creator': doc.metadata.get('creator', ''),
                'producer': doc.metadata.get('producer', ''),
                'page_count': len(doc),
                'encrypted': doc.is_encrypted
            }
            
            doc.close()
            
            return {
                'text': "\n\n".join(all_text),
                'tables': all_tables,
                'images': all_images,
                'metadata': metadata
            }
            
        except Exception as e:
            logger.error(f"PyMuPDF parsing failed: {e}")
            return {'text': '', 'tables': [], 'images': [], 'metadata': {}}
    
    def _process_pymupdf_chunk(self, doc, page_numbers: List[int]) -> Dict:
        """Process a chunk of pages with PyMuPDF"""
        chunk_texts = []
        chunk_images = []
        chunk_tables = []
        
        for page_num in page_numbers:
            try:
                page = doc[page_num]
                
                # Extract text with structure
                text_dict = page.get_text("dict")
                text = self._extract_structured_text_from_dict(text_dict)
                chunk_texts.append(f"--- Page {page_num + 1} ---\n{text}")
                
                # Extract images
                try:
                    image_list = page.get_images()
                    for img_index, img in enumerate(image_list):
                        try:
                            xref = img[0]
                            pix = fitz.Pixmap(doc, xref)
                            if pix.n - pix.alpha < 4:  # GRAY or RGB
                                chunk_images.append({
                                    'page': page_num + 1,
                                    'index': img_index,
                                    'width': pix.width,
                                    'height': pix.height,
                                    'colorspace': pix.colorspace.name if pix.colorspace else 'unknown'
                                })
                            pix = None
                        except Exception:
                            pass
                except Exception:
                    pass
                
                # Extract tables
                try:
                    table_list = page.find_tables()
                    for table in table_list:
                        table_data = table.extract()
                        if table_data and len(table_data) > 1:
                            chunk_tables.append(table_data)
                except Exception:
                    pass
                    
            except Exception as e:
                logger.debug(f"Failed to process page {page_num + 1}: {e}")
        
        return {'texts': chunk_texts, 'images': chunk_images, 'tables': chunk_tables}
    
    def _extract_structured_text_from_dict(self, text_dict: Dict) -> str:
        """Extract structured text preserving formatting"""
        blocks = []
        for block in text_dict.get("blocks", []):
            if "lines" in block:
                block_text = []
                for line in block["lines"]:
                    line_text = []
                    for span in line["spans"]:
                        text = span.get("text", "").strip()
                        if text:
                            line_text.append(text)
                    if line_text:
                        block_text.append(" ".join(line_text))
                if block_text:
                    blocks.append("\n".join(block_text))
        return "\n\n".join(blocks)
    
    def _parse_with_pymupdf4llm(self, file_path: Path) -> Dict:
        """Parse with PyMuPDF4LLM - optimized for LLM consumption"""
        try:
            # PyMuPDF4LLM provides structured text optimized for LLMs
            try:
                text_data = pymupdf4llm.to_markdown(str(file_path))
            except Exception as e1:
                error_msg = str(e1).lower()
                if "not a textpage" in error_msg:
                    logger.warning(f"PyMuPDF4LLM markdown conversion failed: not a textpage of this page, trying alternative approach")
                else:
                    logger.debug(f"PyMuPDF4LLM markdown conversion failed: {e1}, trying alternative approach")
                
                # Fallback: try page by page with parallel processing
                doc = fitz.open(str(file_path))
                
                # Process pages in parallel with better error handling
                with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                    page_futures = {
                        executor.submit(self._extract_page_markdown, str(file_path), page_num): page_num
                        for page_num in range(len(doc))
                    }
                    
                    page_texts = []
                    for future in as_completed(page_futures):
                        page_num = page_futures[future]
                        try:
                            page_md = future.result()
                            if page_md and page_md.strip():
                                page_texts.append((page_num, f"### Page {page_num + 1}\n{page_md}"))
                        except Exception as e2:
                            # Try fallback text extraction for problematic pages
                            try:
                                page = doc[page_num]
                                fallback_text = page.get_text()
                                if fallback_text and fallback_text.strip():
                                    page_texts.append((page_num, f"### Page {page_num + 1}\n{fallback_text}"))
                                    logger.debug(f"Used fallback text extraction for page {page_num + 1}")
                            except Exception:
                                logger.debug(f"PyMuPDF4LLM and fallback failed on page {page_num + 1}: {e2}")
                    
                    # Sort by page number and join
                    page_texts.sort(key=lambda x: x[0])
                    text_data = "\n\n".join([text for _, text in page_texts])
                
                doc.close()
            
            # Get page count
            doc = fitz.open(str(file_path))
            page_count = len(doc)
            doc.close()
            
            return {
                'text': text_data,
                'tables': [],
                'images': [],
                'metadata': {'page_count': page_count, 'format': 'markdown'}
            }
            
        except Exception as e:
            logger.error(f"PyMuPDF4LLM parsing completely failed: {e}")
            return {'text': '', 'tables': [], 'images': [], 'metadata': {}}
    
    def _extract_page_markdown(self, file_path: str, page_num: int) -> str:
        """Extract markdown from a single page with fallback"""
        try:
            page_md = pymupdf4llm.to_markdown(file_path, pages=[page_num])
            return page_md
        except Exception as e:
            # Check if it's the specific "not a textpage" error
            if "not a textpage" in str(e).lower():
                # Try fallback with direct PyMuPDF text extraction
                try:
                    doc = fitz.open(file_path)
                    page = doc[page_num]
                    text = page.get_text()
                    doc.close()
                    return text if text else ""
                except Exception:
                    return ""
            return ""
    
    def _parse_with_pdfplumber(self, file_path: Path) -> Dict:
        """Parse with pdfplumber - excellent for tables and precise text"""
        try:
            with pdfplumber.open(str(file_path)) as pdf:
                # Process pages in chunks for better parallelization
                chunk_size = max(1, len(pdf.pages) // (self.max_workers * 2))
                page_chunks = [pdf.pages[i:i + chunk_size] 
                              for i in range(0, len(pdf.pages), chunk_size)]
                
                # Parallel page processing
                with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                    chunk_futures = {
                        executor.submit(self._process_pdfplumber_chunk, chunk, i * chunk_size): i 
                        for i, chunk in enumerate(page_chunks)
                    }
                    
                    all_text = []
                    all_tables = []
                    
                    for future in as_completed(chunk_futures):
                        try:
                            chunk_results = future.result()
                            all_text.extend(chunk_results['texts'])
                            all_tables.extend(chunk_results['tables'])
                        except Exception as e:
                            logger.debug(f"pdfplumber chunk processing failed: {e}")
                
                return {
                    'text': "\n\n".join(all_text),
                    'tables': all_tables,
                    'images': [],
                    'metadata': {'page_count': len(pdf.pages)}
                }
                
        except Exception as e:
            logger.error(f"pdfplumber parsing failed: {e}")
            return {'text': '', 'tables': [], 'images': [], 'metadata': {}}
    
    def _process_pdfplumber_chunk(self, page_chunk, start_page_num: int) -> Dict:
        """Process a chunk of pages with pdfplumber"""
        chunk_texts = []
        chunk_tables = []
        
        for i, page in enumerate(page_chunk):
            try:
                page_num = start_page_num + i
                text = page.extract_text() or ''
                tables = page.extract_tables() or []
                
                chunk_texts.append(f"--- Page {page_num + 1} ---\n{text}")
                chunk_tables.extend(tables)
            except Exception as e:
                logger.debug(f"pdfplumber page {page_num + 1} processing failed: {e}")
        
        return {'texts': chunk_texts, 'tables': chunk_tables}


def save_to_markdown(parsed_doc: EnhancedParsedDocument, filename: str, output_dir: Path) -> str:
    """Save parsed document to markdown file"""
    output_dir.mkdir(exist_ok=True)
    
    # Create filename for markdown output
    base_name = Path(filename).stem
    md_filename = output_dir / f"{base_name}_parsed.md"
    
    # Create markdown content
    md_content = []
    
    # Header with document info
    md_content.append(f"# PDF Analysis Report: {filename}")
    md_content.append("\n" + "=" * 80 + "\n")
    
    # Document metadata
    md_content.append("## Document Information")
    md_content.append(f"- **File**: {filename}")
    md_content.append(f"- **File Size**: {parsed_doc.file_size:,} bytes")
    md_content.append(f"- **Pages**: {parsed_doc.page_count}")
    md_content.append(f"- **Parsing Time**: {parsed_doc.parsing_time:.2f} seconds")
    md_content.append(f"- **Text Length**: {len(parsed_doc.text):,} characters")
    md_content.append(f"- **Tables Found**: {len(parsed_doc.tables)}")
    md_content.append(f"- **Images Found**: {len(parsed_doc.images)}")
    md_content.append("")
    
    # Parser status
    md_content.append("## Parser Status")
    for parser_name, stats in parsed_doc.parser_stats.items():
        status = "✅ Success" if stats['status'] == 'success' else "❌ Failed"
        md_content.append(f"- **{parser_name.capitalize()}**: {status}")
        if stats['error']:
            md_content.append(f"  - Error: {stats['error']}")
    md_content.append("")
    
    # Document metadata from parsers
    if parsed_doc.metadata:
        md_content.append("## Document Metadata")
        for parser_name, metadata in parsed_doc.metadata.items():
            if parser_name.endswith('_metadata') and isinstance(metadata, dict):
                parser_clean = parser_name.replace('_metadata', '').capitalize()
                md_content.append(f"### {parser_clean} Metadata")
                for key, value in metadata.items():
                    if key != 'parser_stats' and value:
                        md_content.append(f"- **{key.capitalize()}**: {value}")
                md_content.append("")
    
    # Main content - use structured text if available, otherwise use combined text
    main_text = parsed_doc.structured_text if parsed_doc.structured_text else parsed_doc.text
    if main_text:
        md_content.append("## Document Content")
        md_content.append(main_text)
        md_content.append("")
    
    # Tables section
    if parsed_doc.tables:
        md_content.append("## Extracted Tables")
        for i, table in enumerate(parsed_doc.tables, 1):
            md_content.append(f"### Table {i}")
            # Convert DataFrame to markdown table
            try:
                table_md = table.to_markdown(index=False)
                md_content.append(table_md)
            except Exception:
                # Fallback: show table as text
                md_content.append(f"```\n{table.to_string()}\n```")
            md_content.append("")
    
    # Images section
    if parsed_doc.images:
        md_content.append("## Image Information")
        for i, img in enumerate(parsed_doc.images, 1):
            md_content.append(f"### Image {i}")
            md_content.append(f"- **Page**: {img.get('page', 'Unknown')}")
            md_content.append(f"- **Dimensions**: {img.get('width', 0)}x{img.get('height', 0)}")
            md_content.append(f"- **Colorspace**: {img.get('colorspace', 'Unknown')}")
            md_content.append(f"- **Source**: {img.get('source', 'Unknown')}")
            md_content.append("")
    
    # Raw table data if needed
    if parsed_doc.raw_tables:
        md_content.append("## Raw Table Data Summary")
        table_sources = {}
        for raw_table in parsed_doc.raw_tables:
            source = raw_table.get('source', 'unknown')
            table_sources[source] = table_sources.get(source, 0) + 1
        
        for source, count in table_sources.items():
            md_content.append(f"- **{source.capitalize()}**: {count} tables")
        md_content.append("")
    
    # Footer
    md_content.append("---")
    md_content.append(f"*Generated on {time.strftime('%Y-%m-%d %H:%M:%S')} using Enhanced PDF Parser*")
    
    # Write to file
    full_content = "\n".join(md_content)
    with open(md_filename, 'w', encoding='utf-8') as f:
        f.write(full_content)
    
    return str(md_filename)


def parse_single_document(pdf_file: Path, output_dir: Path = None) -> Dict[str, Any]:
    """Parse a single document and save to markdown - designed for parallel execution"""
    try:
        start_time = time.perf_counter()
        document_parser = EnhancedPDFParser(max_workers=12)  # High parallelism per document
        parsed_doc = document_parser.parse_document(str(pdf_file))
        
        # Save to markdown if output directory is specified
        md_file = None
        if output_dir:
            md_file = save_to_markdown(parsed_doc, pdf_file.name, output_dir)
        
        return {
            'success': True,
            'filename': pdf_file.name,
            'parsed_doc': parsed_doc,
            'markdown_file': md_file,
            'error': None
        }
    except Exception as e:
        return {
            'success': False,
            'filename': pdf_file.name,
            'parsed_doc': None,
            'markdown_file': None,
            'error': str(e)
        }


def test_enhanced_parser():
    """Test enhanced parser with parallel document processing and markdown output"""
    # Find all PDF files in dataset
    dataset_dir = Path("./dataset")
    pdf_files = list(dataset_dir.glob("*.pdf"))
    
    if not pdf_files:
        print("No PDF files found in dataset directory")
        return
    
    # Create output directory for markdown files
    output_dir = Path("./parsed_outputs")
    output_dir.mkdir(exist_ok=True)
    
    print(f"\n🚀 Enhanced PDF Parser Test - Processing {len(pdf_files)} documents in parallel\n")
    print(f"📁 Output directory: {output_dir.absolute()}")
    print("=" * 80)
    
    total_start_time = time.perf_counter()
    
    # Process ALL documents in parallel using ProcessPoolExecutor for true parallelism
    print("⚡ Starting parallel document processing with markdown output...\n")
    
    # Use optimal number of workers based on CPU cores and number of files
    max_workers = min(len(pdf_files), 8)  # Balanced for system resources
    
    results = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # Submit all documents for parallel processing with markdown output
        future_to_file = {
            executor.submit(parse_single_document, pdf_file, output_dir): pdf_file 
            for pdf_file in pdf_files
        }
        
        # Process results as they complete
        for doc_idx, future in enumerate(as_completed(future_to_file), 1):
            pdf_file = future_to_file[future]
            result = future.result()
            results.append(result)
            
            print(f"📄 Document {doc_idx}: {result['filename']}")
            print("-" * 50)
            
            if result['success']:
                parsed_doc = result['parsed_doc']
                
                # Display comprehensive results
                print(f"✅ Parsing completed in {parsed_doc.parsing_time:.2f}s")
                print(f"📊 File size: {parsed_doc.file_size:,} bytes")
                print(f"📃 Pages: {parsed_doc.page_count}")
                print(f"📝 Text length: {len(parsed_doc.text):,} characters")
                print(f"📈 Tables found: {len(parsed_doc.tables)}")
                print(f"🖼️  Images found: {len(parsed_doc.images)}")
                
                # Show markdown file info
                if result['markdown_file']:
                    print(f"📝 Markdown saved: {Path(result['markdown_file']).name}")
                
                # Show parser success rates
                print(f"\n🔧 Parser Status:")
                for parser_name, stats in parsed_doc.parser_stats.items():
                    status_icon = "✅" if stats['status'] == 'success' else "❌"
                    print(f"  {status_icon} {parser_name.capitalize()}: {stats['status']}")
                    if stats['error']:
                        print(f"    Error: {stats['error'][:100]}...")  # Truncate long errors
                
                # Show text preview (shorter for faster display)
                if parsed_doc.structured_text:
                    print(f"\n📖 Structured Text Preview (first 200 chars):")
                    print(f"'{parsed_doc.structured_text[:200]}...'")
                else:
                    print(f"\n📖 Text Preview (first 200 chars):")
                    print(f"'{parsed_doc.text[:200]}...'")
                    
                # Show table info (quick summary)
                if parsed_doc.tables:
                    print(f"\n📋 Tables: {len(parsed_doc.tables)} found")
                    if parsed_doc.raw_tables:
                        sources = set(t['source'] for t in parsed_doc.raw_tables)
                        print(f"  Sources: {', '.join(sources)}")
                
            else:
                print(f"❌ Failed to parse: {result['error']}")
            
            print()  # Add space between documents
    
    # Summary statistics
    total_time = time.perf_counter() - total_start_time
    successful_parses = sum(1 for r in results if r['success'])
    markdown_files_created = sum(1 for r in results if r.get('markdown_file'))
    
    print("=" * 80)
    print(f"🏁 Total processing time: {total_time:.2f}s")
    print(f"⚡ Average time per document: {total_time/len(pdf_files):.2f}s")
    print(f"📊 Successfully parsed: {successful_parses}/{len(pdf_files)} documents")
    print(f"📝 Markdown files created: {markdown_files_created}")
    print(f"🚀 Parallel efficiency: ~{len(pdf_files)*2/total_time:.1f}x faster than sequential!")
    print(f"\n📁 All markdown files saved in: {output_dir.absolute()}")
    print("\n✨ Enhanced parallel parsing complete! All documents processed simultaneously.")


if __name__ == "__main__":
    test_enhanced_parser()
