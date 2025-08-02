"""
Document loader for insurance policy markdown files.
Extracts content and metadata for RAG system.
"""
import os
import re
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from datetime import datetime
import hashlib


@dataclass
class DocumentChunk:
    """A chunk of document content with metadata."""
    chunk_id: str
    content: str
    metadata: Dict[str, Any]
    document_id: str
    chunk_index: int
    chunk_type: str  # 'text', 'table', 'metadata'


@dataclass
class InsuranceDocument:
    """Parsed insurance document with metadata."""
    document_id: str
    filename: str
    content: str
    metadata: Dict[str, Any]
    chunks: List[DocumentChunk]
    file_size: int
    processed_at: datetime


class MarkdownDocumentLoader:
    """Loader for insurance policy markdown documents."""
    
    def __init__(self, documents_path: str = "parsed_outputs"):
        self.documents_path = Path(documents_path)
        self.policy_type_patterns = {
            'health': r'(?i)(health|medical|hospitalization|illness|disease|treatment)',
            'auto': r'(?i)(auto|vehicle|car|motor|driving|accident)',
            'life': r'(?i)(life|death|mortality|beneficiary|nominee)',
            'home': r'(?i)(home|property|house|dwelling|contents)',
            'travel': r'(?i)(travel|trip|journey|destination|abroad)'
        }
    
    def load_all_documents(self) -> List[InsuranceDocument]:
        """Load all markdown documents from the directory."""
        documents = []
        
        for md_file in self.documents_path.glob("*.md"):
            try:
                doc = self.load_document(md_file)
                if doc:
                    documents.append(doc)
                    print(f"✓ Loaded: {doc.filename} ({len(doc.chunks)} chunks)")
            except Exception as e:
                print(f"✗ Failed to load {md_file.name}: {e}")
        
        return documents
    
    def load_document(self, file_path: Path) -> Optional[InsuranceDocument]:
        """Load a single markdown document."""
        if not file_path.exists():
            return None
        
        content = file_path.read_text(encoding='utf-8')
        file_size = file_path.stat().st_size
        
        # Generate document ID from content hash
        doc_id = hashlib.md5(content.encode()).hexdigest()[:12]
        
        # Extract metadata from document structure
        metadata = self._extract_document_metadata(content, file_path.name)
        
        # Create chunks from the document
        chunks = self._create_chunks(content, doc_id, metadata)
        
        return InsuranceDocument(
            document_id=doc_id,
            filename=file_path.name,
            content=content,
            metadata=metadata,
            chunks=chunks,
            file_size=file_size,
            processed_at=datetime.now()
        )
    
    def _extract_document_metadata(self, content: str, filename: str) -> Dict[str, Any]:
        """Extract metadata from document content."""
        metadata = {
            'filename': filename,
            'source': 'parsed_pdf',
            'language': 'en'
        }
        
        # Extract basic document info
        if "## Document Information" in content:
            info_section = self._extract_section(content, "## Document Information")
            metadata.update(self._parse_info_section(info_section))
        
        # Detect policy type
        metadata['policy_type'] = self._detect_policy_type(content)
        
        # Extract parser status
        if "## Parser Status" in content:
            parser_section = self._extract_section(content, "## Parser Status")
            metadata['parser_info'] = self._parse_parser_status(parser_section)
        
        # Extract coverage and amounts
        metadata.update(self._extract_financial_info(content))
        
        # Extract dates
        metadata['dates'] = self._extract_dates(content)
        
        return metadata
    
    def _extract_section(self, content: str, section_header: str) -> str:
        """Extract content of a specific section."""
        pattern = rf"{re.escape(section_header)}(.*?)(?=##|$)"
        match = re.search(pattern, content, re.DOTALL)
        return match.group(1).strip() if match else ""
    
    def _parse_info_section(self, info_section: str) -> Dict[str, Any]:
        """Parse document information section."""
        info = {}
        
        # Extract key-value pairs
        for line in info_section.split('\n'):
            if '**' in line and ':' in line:
                key_match = re.search(r'\*\*(.*?)\*\*:\s*(.*)', line)
                if key_match:
                    key = key_match.group(1).lower().replace(' ', '_')
                    value = key_match.group(2).strip()
                    
                    # Convert numeric values
                    if key in ['file_size', 'pages', 'text_length', 'tables_found', 'images_found']:
                        try:
                            # Remove commas and convert to int
                            value = int(value.replace(',', '').split()[0])
                        except:
                            pass
                    elif key == 'parsing_time':
                        try:
                            value = float(value.split()[0])
                        except:
                            pass
                    
                    info[key] = value
        
        return info
    
    def _detect_policy_type(self, content: str) -> str:
        """Detect insurance policy type from content."""
        content_lower = content.lower()
        
        scores = {}
        for policy_type, pattern in self.policy_type_patterns.items():
            matches = len(re.findall(pattern, content_lower))
            scores[policy_type] = matches
        
        # Return the policy type with highest score, or 'unknown'
        if scores and max(scores.values()) > 0:
            return max(scores, key=scores.get)
        return 'unknown'
    
    def _parse_parser_status(self, parser_section: str) -> Dict[str, str]:
        """Parse parser status information."""
        status = {}
        for line in parser_section.split('\n'):
            if '**' in line and ':' in line:
                match = re.search(r'\*\*(.*?)\*\*:\s*(.*)', line)
                if match:
                    parser_name = match.group(1).lower()
                    status_text = match.group(2).strip()
                    status[parser_name] = 'success' if '✅' in status_text else 'failed'
        return status
    
    def _extract_financial_info(self, content: str) -> Dict[str, Any]:
        """Extract financial information like coverage amounts, premiums."""
        financial_info = {}
        
        # Look for currency amounts
        currency_patterns = [
            r'₹\s*(\d+(?:,\d+)*(?:\.\d+)?)',
            r'Rs\.?\s*(\d+(?:,\d+)*(?:\.\d+)?)',
            r'USD\s*(\d+(?:,\d+)*(?:\.\d+)?)',
            r'\$\s*(\d+(?:,\d+)*(?:\.\d+)?)'
        ]
        
        amounts = []
        for pattern in currency_patterns:
            matches = re.findall(pattern, content)
            for match in matches:
                try:
                    amount = float(match.replace(',', ''))
                    amounts.append(amount)
                except:
                    pass
        
        if amounts:
            financial_info['mentioned_amounts'] = list(set(amounts))
            financial_info['max_amount'] = max(amounts)
            financial_info['min_amount'] = min(amounts)
        
        # Look for specific insurance terms
        terms = {
            'sum_insured': r'sum insured.*?₹\s*(\d+(?:,\d+)*)',
            'premium': r'premium.*?₹\s*(\d+(?:,\d+)*)',
            'deductible': r'deductible.*?₹\s*(\d+(?:,\d+)*)',
            'copay': r'co-?pay.*?₹\s*(\d+(?:,\d+)*)'
        }
        
        for term, pattern in terms.items():
            match = re.search(pattern, content, re.IGNORECASE)
            if match:
                try:
                    financial_info[term] = float(match.group(1).replace(',', ''))
                except:
                    pass
        
        return financial_info
    
    def _extract_dates(self, content: str) -> List[str]:
        """Extract dates from document content."""
        date_patterns = [
            r'\b(\d{1,2}[-/]\d{1,2}[-/]\d{4})\b',
            r'\b(\d{4}[-/]\d{1,2}[-/]\d{1,2})\b',
            r'\b(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4})\b'
        ]
        
        dates = []
        for pattern in date_patterns:
            matches = re.findall(pattern, content, re.IGNORECASE)
            dates.extend(matches)
        
        return list(set(dates))
    
    def _create_chunks(self, content: str, doc_id: str, metadata: Dict[str, Any]) -> List[DocumentChunk]:
        """Create semantic chunks from document content."""
        chunks = []
        
        # Split content into sections
        sections = re.split(r'\n## ', content)
        
        for i, section in enumerate(sections):
            if not section.strip():
                continue
            
            # Add section header back (except for first section)
            if i > 0:
                section = "## " + section
            
            # Determine chunk type
            chunk_type = self._determine_chunk_type(section)
            
            # Create chunk metadata
            chunk_metadata = metadata.copy()
            chunk_metadata.update({
                'section_index': i,
                'chunk_type': chunk_type,
                'section_title': self._extract_section_title(section),
                'word_count': len(section.split()),
                'char_count': len(section)
            })
            
            # Generate chunk ID
            chunk_id = f"{doc_id}_chunk_{i:03d}"
            
            chunk = DocumentChunk(
                chunk_id=chunk_id,
                content=section.strip(),
                metadata=chunk_metadata,
                document_id=doc_id,
                chunk_index=i,
                chunk_type=chunk_type
            )
            
            chunks.append(chunk)
        
        return chunks
    
    def _determine_chunk_type(self, content: str) -> str:
        """Determine the type of content chunk."""
        if "## Extracted Tables" in content or "|" in content:
            return "table"
        elif "## Document Information" in content or "## Parser Status" in content:
            return "metadata"
        elif "## Image Information" in content:
            return "image_info"
        else:
            return "text"
    
    def _extract_section_title(self, section: str) -> str:
        """Extract the title of a section."""
        lines = section.strip().split('\n')
        for line in lines[:3]:  # Check first 3 lines
            if line.startswith('#'):
                return line.strip('#').strip()
        return "Untitled Section"


# Example usage
if __name__ == "__main__":
    loader = MarkdownDocumentLoader()
    documents = loader.load_all_documents()
    
    print(f"\n📄 Loaded {len(documents)} documents:")
    for doc in documents:
        print(f"  - {doc.filename}: {len(doc.chunks)} chunks, {doc.metadata.get('policy_type', 'unknown')} policy")
