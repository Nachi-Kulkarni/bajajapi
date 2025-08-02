"""Document processor for handling PDF downloads and processing"""

import os
import sys
import tempfile
import requests
import hashlib
from pathlib import Path
from typing import Optional, Dict, Any
import logging
from urllib.parse import urlparse

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent))

logger = logging.getLogger(__name__)

class DocumentProcessor:
    """Handles document download, processing, and caching"""
    
    def __init__(self, cache_dir: str = "cache/documents", max_file_size: int = 50 * 1024 * 1024, max_content_size: int = 10 * 1024 * 1024):
        """
        Initialize document processor
        
        Args:
            cache_dir: Directory to cache downloaded documents
            max_file_size: Maximum file size in bytes (default 50MB)
            max_content_size: Maximum processed content size in bytes (default 10MB)
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_file_size = max_file_size
        self.max_content_size = max_content_size
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Bajaj-Insurance-RAG-Bot/1.0'
        })
        # Add timeout to prevent hanging requests
        self.session.timeout = 60
    
    def _get_cache_key(self, url: str) -> str:
        """Generate cache key from URL"""
        return hashlib.md5(url.encode()).hexdigest()
    
    def _get_cached_file_path(self, cache_key: str) -> Path:
        """Get cached file path"""
        return self.cache_dir / f"{cache_key}.pdf"
    
    def _download_document(self, url: str) -> Path:
        """Download document from URL with caching"""
        cache_key = self._get_cache_key(url)
        cached_file = self._get_cached_file_path(cache_key)
        
        # Return cached file if exists
        if cached_file.exists():
            logger.info(f"Using cached document: {cached_file}")
            return cached_file
        
        logger.info(f"Downloading document from: {url}")
        
        try:
            # Validate URL
            parsed_url = urlparse(url)
            if not parsed_url.scheme:
                raise ValueError(f"Invalid URL: {url}")
            
            # Handle local file URLs
            if parsed_url.scheme == 'file':
                # Handle both absolute and relative paths
                # Fix for incorrect file:// URL format (file://path instead of file:///path)
                if parsed_url.netloc:
                    # Handle common incorrect formats
                    if parsed_url.netloc in ['localhost', '.']:
                        # file://localhost/path or file://./path - use only the path
                        url_path = parsed_url.path
                    elif not parsed_url.path.startswith('/'):
                        # URL like file://dataset/file.pdf - netloc contains part of path
                        url_path = parsed_url.netloc + '/' + parsed_url.path if parsed_url.path else parsed_url.netloc
                    else:
                        # URL like file://dataset/file.pdf where netloc='dataset' and path='/file.pdf'
                        # This is malformed - should be file:///dataset/file.pdf
                        # Treat netloc as part of the relative path
                        url_path = parsed_url.netloc + parsed_url.path
                else:
                    # Correct format: file:///path/file.pdf
                    url_path = parsed_url.path
                
                # For file:// URLs, treat all paths as relative to project root unless they are clearly absolute system paths
                # Find project root by looking for key directories (dataset, src, etc.)
                current_path = Path(__file__).resolve()
                project_root = None
                
                # Walk up the directory tree to find the project root
                for parent in current_path.parents:
                    if (parent / 'dataset').exists() and (parent / 'src').exists():
                        project_root = parent
                        break
                
                # Fallback to the original method if project root not found
                if project_root is None:
                    project_root = Path(__file__).parent.parent.parent
                
                logger.info(f"Project root detected: {project_root}")
                logger.info(f"URL path: {url_path}")
                
                # Determine if this is an absolute system path or relative to project root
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
                    # True absolute system path - use as is
                    local_path = Path(url_path)
                    logger.info(f"Using absolute system path: {local_path}")
                else:
                    # Relative path - resolve against project root
                    # Remove leading slash if present (common in file:// URLs)
                    clean_path = url_path.lstrip('/')
                    local_path = project_root / clean_path
                    logger.info(f"Constructed relative path: {clean_path} -> {local_path}")
                
                logger.info(f"Checking if file exists: {local_path}")
                if not local_path.exists():
                    logger.error(f"File does not exist at: {local_path}")
                    # List contents of parent directory for debugging
                    if local_path.parent.exists():
                        logger.info(f"Contents of {local_path.parent}: {list(local_path.parent.iterdir())}")
                    raise ValueError(f"Local file not found: {local_path}")
                if not local_path.suffix.lower() == '.pdf':
                    raise ValueError(f"Local file must be a PDF: {local_path}")
                
                # Copy local file to cache
                import shutil
                shutil.copy2(local_path, cached_file)
                logger.info(f"Local file copied to cache: {cached_file}")
                return cached_file
            
            # Validate HTTP/HTTPS URLs
            if not parsed_url.netloc:
                raise ValueError(f"Invalid URL: {url}")
            
            # Download with streaming to handle large files and prevent memory issues
            response = self.session.get(url, stream=True, timeout=60)
            response.raise_for_status()
            
            # Check content type
            content_type = response.headers.get('content-type', '').lower()
            if 'pdf' not in content_type and not url.lower().endswith('.pdf'):
                logger.warning(f"Content type may not be PDF: {content_type}")
            
            # Check file size to prevent OOM
            content_length = response.headers.get('content-length')
            if content_length and int(content_length) > self.max_file_size:
                raise ValueError(f"Document file too large ({content_length} bytes). Maximum allowed size is {self.max_file_size // (1024*1024)}MB. Please use a smaller document or split it into multiple files.")
            
            # Download to temporary file first
            with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as temp_file:
                downloaded_size = 0
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        temp_file.write(chunk)
                        downloaded_size += len(chunk)
                        
                        # Check size during download to prevent OOM
                        if downloaded_size > self.max_file_size:
                            os.unlink(temp_file.name)
                            raise ValueError(f"Document file too large during download ({downloaded_size} bytes). Maximum allowed size is {self.max_file_size // (1024*1024)}MB. Please use a smaller document.")
                
                temp_path = Path(temp_file.name)
            
            # Move to cache
            temp_path.rename(cached_file)
            logger.info(f"Document downloaded and cached: {cached_file} ({downloaded_size} bytes)")
            
            return cached_file
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to download document: {e}")
            raise ValueError(f"Failed to download document: {e}")
        except Exception as e:
            logger.error(f"Error processing document download: {e}")
            raise
    
    def _parse_document(self, file_path: Path) -> tuple[str, Dict[str, Any]]:
        """Parse PDF document using the advanced parser with enhanced capabilities"""
        try:
            # Prioritize the advanced root parser with parallel processing, OCR, table extraction, and image processing
            try:
                # Import the advanced parser from project root
                import sys
                from pathlib import Path
                root_path = Path(__file__).parent.parent.parent
                if str(root_path) not in sys.path:
                    sys.path.insert(0, str(root_path))
                
                from enhanced_pdf_parser_fixed import EnhancedPDFParser
                parser = EnhancedPDFParser(max_workers=8)  # Use parallel processing
                
                # Parse the document using the advanced parse_document method
                logger.info(f"Parsing document with advanced parser: {file_path}")
                parsed_doc = parser.parse_document(str(file_path))
                
                # Use structured text if available, otherwise use combined text
                parsed_content = parsed_doc.structured_text if parsed_doc.structured_text else parsed_doc.text
                
                # Check content size to prevent memory issues
                if len(parsed_content) > self.max_content_size:
                    logger.warning(f"Parsed content is very large ({len(parsed_content)} chars), truncating to prevent memory issues")
                    parsed_content = parsed_content[:self.max_content_size] + "\n\n[Content truncated due to size limitations. Please use a smaller document for complete processing.]"
                
                # Enhanced metadata with parser stats and additional info
                metadata = parsed_doc.metadata.copy()
                metadata.update({
                    'parser_type': 'advanced_enhanced',
                    'parsing_time': parsed_doc.parsing_time,
                    'page_count': parsed_doc.page_count,
                    'tables_found': len(parsed_doc.tables),
                    'images_found': len(parsed_doc.images),
                    'text_length': len(parsed_content),
                    'structured_text_available': bool(parsed_doc.structured_text),
                    'parser_stats': parsed_doc.parser_stats,
                    'content_truncated': len(parsed_content) >= self.max_content_size
                })
                
                logger.info(f"Advanced parsing completed successfully. Content: {len(parsed_content)} chars, Tables: {len(parsed_doc.tables)}, Images: {len(parsed_doc.images)}")
                
            except (ImportError, AttributeError) as e:
                logger.warning(f"Advanced parser not available ({e}), falling back to simple parser")
                # Fallback to simple local parser only if advanced parser fails
                from src.api.enhanced_pdf_parser_fixed import EnhancedPDFParser
                parser = EnhancedPDFParser()
                
                logger.info(f"Parsing document with simple parser: {file_path}")
                parsed_content, metadata = parser.parse_pdf(str(file_path))
                
                # Check content size for fallback parser too
                if len(parsed_content) > self.max_content_size:
                    logger.warning(f"Parsed content is very large ({len(parsed_content)} chars), truncating to prevent memory issues")
                    parsed_content = parsed_content[:self.max_content_size] + "\n\n[Content truncated due to size limitations. Please use a smaller document for complete processing.]"
                    metadata['content_truncated'] = True
                else:
                    metadata['content_truncated'] = False
                    
                metadata['parser_type'] = 'simple_fallback'
            
            return parsed_content, metadata
            
        except ImportError as e:
            logger.error(f"No PDF parser available: {e}")
            raise ValueError(f"PDF parsing capability not available: {e}")
        except Exception as e:
            logger.error(f"Failed to parse document: {e}")
            raise ValueError(f"Failed to parse document: {e}")
    
    def process_document_from_url(self, url: str) -> tuple[str, Dict[str, Any]]:
        """
        Download and process document from URL
        
        Args:
            url: URL to download document from
            
        Returns:
            tuple: (parsed_content, metadata)
        """
        try:
            # Download document
            file_path = self._download_document(url)
            
            # Parse document
            content, metadata = self._parse_document(file_path)
            
            # Add processing metadata
            metadata.update({
                'source_url': url,
                'cached_file': str(file_path),
                'file_size': file_path.stat().st_size
            })
            
            return content, metadata
            
        except Exception as e:
            logger.error(f"Failed to process document from URL {url}: {e}")
            raise
    
    def cleanup_cache(self, max_age_days: int = 7):
        """Clean up old cached files"""
        import time
        
        current_time = time.time()
        max_age_seconds = max_age_days * 24 * 60 * 60
        
        for file_path in self.cache_dir.glob('*.pdf'):
            if current_time - file_path.stat().st_mtime > max_age_seconds:
                try:
                    file_path.unlink()
                    logger.info(f"Cleaned up old cached file: {file_path}")
                except Exception as e:
                    logger.warning(f"Failed to clean up {file_path}: {e}")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        cache_files = list(self.cache_dir.glob('*.pdf'))
        total_size = sum(f.stat().st_size for f in cache_files)
        
        return {
            'cache_dir': str(self.cache_dir),
            'cached_files': len(cache_files),
            'total_cache_size': total_size,
            'total_cache_size_mb': round(total_size / (1024 * 1024), 2)
        }