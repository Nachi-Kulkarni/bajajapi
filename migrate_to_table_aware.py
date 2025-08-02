"""
Migration script to upgrade existing parsed documents to use table-aware features
"""
import sys
import os
import json
import pandas as pd
from pathlib import Path
import shutil
from typing import Dict, List, Any

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))


def migrate_existing_tables():
    """Convert existing table data to structured format"""
    
    parsed_dir = Path("parsed_outputs")
    if not parsed_dir.exists():
        print("❌ parsed_outputs directory not found")
        return
    
    # Find all table files
    table_files = list(parsed_dir.glob("*_tables.json"))
    
    if not table_files:
        print("ℹ️ No table files found to migrate")
        return
    
    print(f"📊 Found {len(table_files)} table files to migrate")
    
    for table_file in table_files:
        try:
            with open(table_file, 'r') as f:
                old_data = json.load(f)
            
            # Convert to new structured format
            new_tables = []
            
            for table_data in old_data:
                if isinstance(table_data, dict) and 'data' in table_data:
                    # Create DataFrame
                    df = pd.DataFrame(table_data['data'])
                    
                    # Identify numerical columns
                    numerical_cols = []
                    for col in df.columns:
                        try:
                            pd.to_numeric(df[col], errors='raise')
                            numerical_cols.append(col)
                        except (ValueError, TypeError):
                            continue
                    
                    # Create new structure
                    new_table = {
                        'table_name': table_data.get('name', f"table_{len(new_tables)}"),
                        'columns': df.columns.tolist(),
                        'data': df.to_dict('records'),
                        'numerical_columns': numerical_cols,
                        'description': table_data.get('description', ''),
                        'source_page': table_data.get('page', 1),
                        'total_rows': len(df),
                        'total_columns': len(df.columns)
                    }
                    
                    new_tables.append(new_table)
            
            # Save new format
            new_file = table_file.parent / f"{table_file.stem}_structured.json"
            with open(new_file, 'w') as f:
                json.dump(new_tables, f, indent=2, default=str)
            
            print(f"✅ Migrated {table_file.name} -> {new_file.name}")
            
        except Exception as e:
            print(f"❌ Error migrating {table_file}: {e}")
    
    print("🔄 Migration completed!")


def update_document_metadata():
    """Update document metadata to include table references"""
    
    parsed_dir = Path("parsed_outputs")
    
    # Find all markdown documents
    md_files = list(parsed_dir.glob("*.md"))
    
    for md_file in md_files:
        try:
            # Look for corresponding table files
            base_name = md_file.stem
            table_files = list(parsed_dir.glob(f"{base_name}*_structured.json"))
            
            if table_files:
                # Create metadata file
                metadata = {
                    'document_id': base_name,
                    'filename': md_file.name,
                    'has_structured_tables': True,
                    'table_files': [str(f.name) for f in table_files],
                    'total_tables': len(table_files),
                    'migration_date': pd.Timestamp.now().isoformat()
                }
                
                metadata_file = parsed_dir / f"{base_name}_metadata.json"
                with open(metadata_file, 'w') as f:
                    json.dump(metadata, f, indent=2)
                
                print(f"✅ Updated metadata for {md_file.name}")
        
        except Exception as e:
            print(f"❌ Error updating metadata for {md_file}: {e}")


def create_backup():
    """Create backup of existing data"""
    
    parsed_dir = Path("parsed_outputs")
    backup_dir = Path("backup_parsed_outputs")
    
    if parsed_dir.exists():
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        
        shutil.copytree(parsed_dir, backup_dir)
        print(f"✅ Backup created at {backup_dir}")
    else:
        print("❌ No parsed_outputs directory to backup")


def main():
    """Run migration process"""
    
    print("🔄 Starting Table-Aware Migration")
    print("=" * 50)
    
    # Create backup
    create_backup()
    
    # Migrate tables
    migrate_existing_tables()
    
    # Update metadata
    update_document_metadata()
    
    print("\n✅ Migration completed successfully!")
    print("\n📋 Next steps:")
    print("1. Run test_table_aware_rag.py to test the new features")
    print("2. Use TableAwareRAGPipeline for enhanced numerical query handling")
    print("3. Check backup_parsed_outputs if you need to rollback")


if __name__ == "__main__":
    main()