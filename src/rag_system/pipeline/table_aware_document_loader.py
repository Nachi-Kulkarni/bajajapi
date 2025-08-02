"""
Enhanced Document Loader with Structured Table Support
Leverages DataFrames from enhanced_pdf_parser_fixed.py for table-aware chunking
"""
import os
import re
import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
import hashlib
import pandas as pd


@dataclass
class StructuredTableChunk:
    """A chunk containing structured table data with DataFrame"""
    chunk_id: str
    table_data: pd.DataFrame
    table_description: str
    metadata: Dict[str, Any]
    document_id: str
    table_index: int
    source_location: str
    numerical_columns: List[str]
    column_types: Dict[str, str]


@dataclass
class DocumentChunk:
    """Enhanced chunk with support for structured data"""
    chunk_id: str
    content: str
    metadata: Dict[str, Any]
    document_id: str
    chunk_index: int
    chunk_type: str  # 'text', 'structured_table', 'metadata', 'table_reference'
    structured_table: Optional[StructuredTableChunk] = None
    table_references: List[str] = None  # References to structured table chunks


@dataclass
class InsuranceDocument:
    """Enhanced document with structured table support"""
    document_id: str
    filename: str
    content: str
    metadata: Dict[str, Any]
    chunks: List[DocumentChunk]
    structured_tables: List[StructuredTableChunk]
    file_size: int
    processed_at: datetime


class TableAwareDocumentLoader:
    """Enhanced loader that preserves structured table data from PDF parser"""
    
    def __init__(self, 
                 documents_path: str = "parsed_outputs",
                 tables_path: str = "parsed_outputs"):
        self.documents_path = Path(documents_path)
        self.tables_path = Path(tables_path)
        self.policy_type_patterns = {
            'health': r'(?i)(health|medical|hospitalization|illness|disease|treatment)',
            'auto': r'(?i)(auto|vehicle|car|motor|driving|accident)',
            'life': r'(?i)(life|death|mortality|beneficiary|nominee)',
            'home': r'(?i)(home|property|house|dwelling|contents)',
            'travel': r'(?i)(travel|trip|journey|destination|abroad)'
        }
    
    def load_all_documents_with_tables(self) -> List[InsuranceDocument]:
        """Load all documents with structured table data"""
        documents = []
        
        # Load markdown documents with their associated tables
        for md_file in self.documents_path.glob("*.md"):
            try:
                # Look for corresponding table JSON file
                table_file = self.tables_path / f"{md_file.stem}_tables.json"
                tables_data = None
                
                if table_file.exists():
                    with open(table_file, 'r', encoding='utf-8') as f:
                        tables_data = json.load(f)
                
                doc = self.load_document_with_tables(md_file, tables_data)
                if doc:
                    documents.append(doc)
                    print(f"✓ Loaded: {doc.filename} ({len(doc.chunks)} chunks, {len(doc.structured_tables)} tables)")
            except Exception as e:
                print(f"✗ Failed to load {md_file.name}: {e}")
        
        # Load standalone table files as documents
        for table_file in self.tables_path.glob("*_table*.json"):
            if table_file.name.endswith('_tables.json'):
                continue  # Skip files already handled above
            
            try:
                doc = self.load_standalone_table_as_document(table_file)
                if doc:
                    documents.append(doc)
                    print(f"✓ Loaded: {doc.filename} ({len(doc.chunks)} chunks, {len(doc.structured_tables)} tables)")
            except Exception as e:
                print(f"✗ Failed to load {table_file.name}: {e}")
        
        return documents
    
    def load_document_with_tables(self, 
                                  file_path: Path, 
                                  tables_data: Optional[List[Dict]] = None) -> Optional[InsuranceDocument]:
        """Load document with structured table data"""
        if not file_path.exists():
            return None
        
        content = file_path.read_text(encoding='utf-8')
        file_size = file_path.stat().st_size
        
        # Generate document ID
        doc_id = hashlib.md5(content.encode()).hexdigest()[:12]
        
        # Extract metadata
        metadata = self._extract_document_metadata(content, file_path.name)
        
        # Load structured tables
        structured_tables = []
        if tables_data:
            structured_tables = self._load_structured_tables(tables_data, doc_id)
        
        # Create enhanced chunks
        chunks = self._create_enhanced_chunks(content, doc_id, metadata, structured_tables)
        
        return InsuranceDocument(
            document_id=doc_id,
            filename=file_path.name,
            content=content,
            metadata=metadata,
            chunks=chunks,
            structured_tables=structured_tables,
            file_size=file_size,
            processed_at=datetime.now()
        )
    
    def _load_structured_tables(self, 
                               tables_data: List[Dict], 
                               doc_id: str) -> List[StructuredTableChunk]:
        """Convert table data to structured table chunks"""
        structured_tables = []
        
        for i, table_info in enumerate(tables_data):
            try:
                # Convert table data to DataFrame
                table_data = table_info.get('data', [])
                if not table_data or len(table_data) < 2:
                    continue
                
                headers = table_data[0]
                rows = table_data[1:]
                
                # Create DataFrame
                df = pd.DataFrame(rows, columns=headers)
                
                # Clean DataFrame
                df = df.dropna(how='all').dropna(axis=1, how='all')
                if df.empty:
                    continue
                
                # Identify numerical columns
                numerical_columns = []
                column_types = {}
                
                for col in df.columns:
                    col_clean = str(col).strip()
                    # Try to convert to numeric
                    try:
                        pd.to_numeric(df[col], errors='raise')
                        numerical_columns.append(col_clean)
                        column_types[col_clean] = 'numeric'
                    except (ValueError, TypeError):
                        column_types[col_clean] = 'text'
                
                # Create table description
                table_description = self._generate_table_description(df, table_info)
                
                # Create structured table chunk
                table_chunk = StructuredTableChunk(
                    chunk_id=f"{doc_id}_table_{i:03d}",
                    table_data=df,
                    table_description=table_description,
                    metadata={
                        'source_parser': table_info.get('source', 'unknown'),
                        'table_index': i,
                        'rows': len(df),
                        'columns': len(df.columns),
                        'column_names': list(df.columns),
                        'numerical_columns': numerical_columns,
                        'has_currency': any('₹' in str(col) or 'rs' in str(col).lower() 
                                          for col in df.columns),
                        'has_amounts': len(numerical_columns) > 0
                    },
                    document_id=doc_id,
                    table_index=i,
                    source_location=table_info.get('source', 'unknown'),
                    numerical_columns=numerical_columns,
                    column_types=column_types
                )
                
                structured_tables.append(table_chunk)
                
            except Exception as e:
                print(f"Warning: Failed to process table {i}: {e}")
                continue
        
        return structured_tables
    
    def _generate_table_description(self, df: pd.DataFrame, table_info: Dict) -> str:
        """Generate a natural language description of the table"""
        description_parts = []
        
        # Basic info
        description_parts.append(f"Table with {len(df)} rows and {len(df.columns)} columns")
        
        # Column names
        col_names = [str(col).strip() for col in df.columns]
        description_parts.append(f"Columns: {', '.join(col_names)}")
        
        # Numerical columns
        numerical_cols = []
        for col in df.columns:
            try:
                pd.to_numeric(df[col], errors='raise')
                numerical_cols.append(str(col).strip())
            except:
                pass
        
        if numerical_cols:
            description_parts.append(f"Numerical data columns: {', '.join(numerical_cols)}")
        
        # Sample data preview
        if len(df) > 0:
            sample_rows = min(3, len(df))
            description_parts.append(f"Sample data (first {sample_rows} rows):")
            for idx, row in df.head(sample_rows).iterrows():
                row_data = []
                for col in df.columns[:3]:  # Show first 3 columns
                    val = str(row[col]).strip()
                    if val and val != 'nan':
                        row_data.append(f"{col}: {val}")
                if row_data:
                    description_parts.append(f"  Row {idx+1}: {', '.join(row_data)}")
        
        return "; ".join(description_parts)
    
    def load_standalone_table_as_document(self, table_file: Path) -> Optional[InsuranceDocument]:
        """Load a standalone table file as a document"""
        try:
            with open(table_file, 'r', encoding='utf-8') as f:
                table_data = json.load(f)
            
            # Create a document ID from the file
            content = json.dumps(table_data, indent=2)
            file_size = table_file.stat().st_size
            doc_id = hashlib.md5(content.encode()).hexdigest()[:12]
            
            # Extract metadata
            metadata = {
                'source_file': str(table_file),
                'table_name': table_data.get('table_name', 'unknown'),
                'columns': table_data.get('columns', []),
                'row_count': len(table_data.get('data', [])),
                'file_type': 'standalone_table',
                'policy_type': self._detect_policy_type_from_filename(table_file.name)
            }
            
            # Convert to structured table
            structured_tables = self._convert_standalone_table_to_structured(table_data, doc_id)
            
            # Create document description as content
            content = self._generate_table_document_content(table_data)
            
            # Create a single chunk for the table document
            chunks = [
                DocumentChunk(
                    chunk_id=f"{doc_id}_table_doc",
                    content=content,
                    metadata=metadata,
                    document_id=doc_id,
                    chunk_index=0,
                    chunk_type="structured_table",
                    structured_table=structured_tables[0] if structured_tables else None,
                    table_references=[t.chunk_id for t in structured_tables]
                )
            ]
            
            return InsuranceDocument(
                document_id=doc_id,
                filename=table_file.name,
                content=content,
                metadata=metadata,
                chunks=chunks,
                structured_tables=structured_tables,
                file_size=file_size,
                processed_at=datetime.now()
            )
            
        except Exception as e:
            print(f"Error loading standalone table {table_file.name}: {e}")
            return None
    
    def _convert_standalone_table_to_structured(self, table_data: Dict, doc_id: str) -> List[StructuredTableChunk]:
        """Convert standalone table JSON to structured table chunks"""
        try:
            # Convert table data to DataFrame
            data = table_data.get('data', [])
            columns = table_data.get('columns', [])
            
            if not data or not columns:
                return []
            
            # Create DataFrame
            df = pd.DataFrame(data, columns=columns)
            
            # Clean DataFrame
            df = df.dropna(how='all').dropna(axis=1, how='all')
            if df.empty:
                return []
            
            # Identify numerical columns
            numerical_columns = table_data.get('numerical_columns', [])
            column_types = {}
            
            for col in df.columns:
                col_clean = str(col).strip()
                if col_clean in numerical_columns:
                    column_types[col_clean] = 'numeric'
                else:
                    try:
                        pd.to_numeric(df[col], errors='raise')
                        if col_clean not in numerical_columns:
                            numerical_columns.append(col_clean)
                        column_types[col_clean] = 'numeric'
                    except (ValueError, TypeError):
                        column_types[col_clean] = 'text'
            
            # Create table description
            table_description = self._generate_table_description(df, {
                'table_name': table_data.get('table_name', 'table'),
                'source': 'standalone_table'
            })
            
            # Create structured table chunk
            table_chunk = StructuredTableChunk(
                chunk_id=f"{doc_id}_standalone_table",
                table_data=df,
                table_description=table_description,
                metadata={
                    'source_parser': 'standalone_table',
                    'table_index': 0,
                    'rows': len(df),
                    'columns': len(df.columns),
                    'column_names': list(df.columns),
                    'numerical_columns': numerical_columns,
                    'has_currency': any('₹' in str(col) or 'rs' in str(col).lower() 
                                      for col in df.columns),
                    'has_amounts': len(numerical_columns) > 0,
                    'table_name': table_data.get('table_name', 'table')
                },
                document_id=doc_id,
                table_index=0,
                source_location='standalone_table',
                numerical_columns=numerical_columns,
                column_types=column_types
            )
            
            return [table_chunk]
            
        except Exception as e:
            print(f"Error converting standalone table: {e}")
            return []
    
    def _generate_table_document_content(self, table_data: Dict) -> str:
        """Generate document content for a standalone table"""
        table_name = table_data.get('table_name', 'Insurance Plans Table')
        columns = table_data.get('columns', [])
        data = table_data.get('data', [])
        
        content_parts = [f"# {table_name}", ""]
        content_parts.append(f"This document contains structured insurance plan data with {len(data)} plans.")
        content_parts.append(f"Columns: {', '.join(columns)}")
        content_parts.append("")
        
        # Add summary of plans
        if data:
            content_parts.append("## Available Plans")
            for plan in data:
                plan_name = plan.get('Plan', 'Unknown')
                content_parts.append(f"- **{plan_name}**: {json.dumps(plan, indent=2)}")
        
        return "\n".join(content_parts)
    
    def _detect_policy_type_from_filename(self, filename: str) -> str:
        """Detect policy type from filename"""
        filename_lower = filename.lower()
        for policy_type, pattern in self.policy_type_patterns.items():
            if re.search(pattern, filename_lower):
                return policy_type
        return 'general'
    
    def _create_enhanced_chunks(self, 
                               content: str, 
                               doc_id: str, 
                               metadata: Dict[str, Any], 
                               structured_tables: List[StructuredTableChunk]) -> List[DocumentChunk]:
        """Create enhanced chunks with table references"""
        chunks = []
        
        # Create table reference map
        table_refs = {table.chunk_id: table for table in structured_tables}
        
        # Split content into sections
        sections = re.split(r'\n## ', content)
        
        for i, section in enumerate(sections):
            if not section.strip():
                continue
            
            # Add section header back
            if i > 0:
                section = "## " + section
            
            # Determine chunk type and handle tables
            chunk_type = self._determine_enhanced_chunk_type(section)
            
            # Create base chunk metadata
            chunk_metadata = metadata.copy()
            chunk_metadata.update({
                'section_index': i,
                'chunk_type': chunk_type,
                'section_title': self._extract_section_title(section),
                'word_count': len(section.split()),
                'char_count': len(section),
                'has_table_references': False,
                'table_count': 0
            })
            
            # Find table references in this section
            section_table_refs = self._find_table_references(section, structured_tables)
            
            if section_table_refs:
                chunk_metadata['table_references'] = [ref.chunk_id for ref in section_table_refs]
                chunk_metadata['has_table_references'] = True
                chunk_metadata['table_count'] = len(section_table_refs)
            
            # Generate chunk ID
            chunk_id = f"{doc_id}_chunk_{i:03d}"
            
            # Create chunk
            chunk = DocumentChunk(
                chunk_id=chunk_id,
                content=section.strip(),
                metadata=chunk_metadata,
                document_id=doc_id,
                chunk_index=i,
                chunk_type=chunk_type,
                structured_table=None,  # Text chunks don't have direct table data
                table_references=section_table_refs
            )
            
            chunks.append(chunk)
        
        # Add separate structured table chunks
        for table_chunk in structured_tables:
            # Create table reference chunk
            table_ref_chunk = DocumentChunk(
                chunk_id=f"{table_chunk.chunk_id}_ref",
                content=table_chunk.table_description,
                metadata={
                    **table_chunk.metadata,
                    'chunk_type': 'structured_table',
                    'table_chunk_id': table_chunk.chunk_id,
                    'is_table_reference': True
                },
                document_id=doc_id,
                chunk_index=len(chunks),
                chunk_type='structured_table',
                structured_table=table_chunk,
                table_references=[table_chunk]
            )
            chunks.append(table_ref_chunk)
        
        return chunks
    
    def _determine_enhanced_chunk_type(self, content: str) -> str:
        """Determine enhanced chunk type"""
        if "## Extracted Tables" in content:
            return "table_section"
        elif "|" in content and "Table" in content:
            return "table_content"
        elif "## Document Information" in content or "## Parser Status" in content:
            return "metadata"
        elif "## Image Information" in content:
            return "image_info"
        else:
            return "text"
    
    def _find_table_references(self, 
                             section: str, 
                             structured_tables: List[StructuredTableChunk]) -> List[StructuredTableChunk]:
        """Find table references within a section"""
        referenced_tables = []
        
        for table in structured_tables:
            # Check if table columns or description appear in section
            table_keywords = table.metadata.get('column_names', [])
            table_desc = table.table_description.lower()
            
            # Simple keyword matching
            section_lower = section.lower()
            matches = 0
            
            for keyword in table_keywords:
                if str(keyword).lower() in section_lower:
                    matches += 1
            
            # If significant overlap, include table reference
            if matches >= 2 or any(str(col).lower() in section_lower 
                                   for col in table.metadata.get('column_names', [])):
                referenced_tables.append(table)
        
        return referenced_tables
    
    def _extract_section_title(self, section: str) -> str:
        """Extract section title"""
        lines = section.strip().split('\n')
        for line in lines[:3]:
            if line.startswith('#'):
                return line.strip('#').strip()
        return "Untitled Section"
    
    def _extract_document_metadata(self, content: str, filename: str) -> Dict[str, Any]:
        """Extract document metadata (same as original)"""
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
        """Extract section content"""
        pattern = rf"{re.escape(section_header)}(.*?)##"
        match = re.search(pattern, content, re.DOTALL)
        return match.group(1).strip() if match else ""
    
    def _parse_info_section(self, info_section: str) -> Dict[str, Any]:
        """Parse document information section"""
        info = {}
        
        for line in info_section.split('\n'):
            if '**' in line and ':' in line:
                key_match = re.search(r'\*\*(.*?)\*\*:\s*(.*)', line)
                if key_match:
                    key = key_match.group(1).lower().replace(' ', '_')
                    value = key_match.group(2).strip()
                    
                    if key in ['file_size', 'pages', 'text_length', 'tables_found', 'images_found']:
                        try:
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
        """Detect insurance policy type"""
        content_lower = content.lower()
        
        scores = {}
        for policy_type, pattern in self.policy_type_patterns.items():
            matches = len(re.findall(pattern, content_lower))
            scores[policy_type] = matches
        
        if scores and max(scores.values()) > 0:
            return max(scores, key=scores.get)
        return 'unknown'
    
    def _parse_parser_status(self, parser_section: str) -> Dict[str, str]:
        """Parse parser status"""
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
        """Extract financial information"""
        financial_info = {}
        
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
        """Extract dates"""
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


# Example usage
if __name__ == "__main__":
    loader = TableAwareDocumentLoader()
    documents = loader.load_all_documents_with_tables()
    
    print(f"\n📄 Loaded {len(documents)} documents with structured tables:")
    for doc in documents:
        print(f"  - {doc.filename}: {len(doc.chunks)} chunks, {len(doc.structured_tables)} structured tables")
        
        # Show table details
        for table in doc.structured_tables[:2]:  # Show first 2 tables
            print(f"    Table {table.table_index}: {table.metadata['rows']}x{table.metadata['columns']} "
                  f"(numerical: {len(table.numerical_columns)} columns)")