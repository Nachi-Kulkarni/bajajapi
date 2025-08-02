# File:// URL Path Resolution Fixes

## Issues Identified and Fixed

### 1. Incorrect URL Parsing Logic

**Problem**: The original logic had flawed handling of file:// URLs with netloc components:
- `file://dataset/dataset1.pdf` was incorrectly parsed as `/dataset/dataset1.pdf` instead of `dataset/dataset1.pdf`
- This caused path resolution failures for relative paths

**Root Cause**: The URL parsing logic concatenated netloc and path with leading slashes, creating malformed paths.

**Fix**: Implemented proper handling for different file:// URL formats:
- `file://dataset/file.pdf` → `dataset/file.pdf` (netloc as path component)
- `file://localhost/path/file.pdf` → `path/file.pdf` (ignore localhost)
- `file://./path/file.pdf` → `path/file.pdf` (ignore dot notation)
- `file:///path/file.pdf` → `path/file.pdf` (standard format)

### 2. Absolute vs Relative Path Detection

**Problem**: The logic for determining absolute system paths was incomplete and could misclassify paths.

**Fix**: Enhanced absolute path detection to include more system directories:
- `/Users/`, `/home/`, `/System/`, `/Applications/`
- Added `/opt/`, `/var/`, `/tmp/` for better coverage

### 3. Path Cleaning Logic

**Problem**: Inconsistent handling of leading slashes in relative paths.

**Fix**: Simplified path cleaning using `lstrip('/')` to remove leading slashes consistently.

## Code Changes Made

### In `src/api/document_processor.py`:

1. **Enhanced URL parsing logic** (lines 72-84):
   ```python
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
   ```

2. **Improved absolute path detection** (lines 107-119):
   ```python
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
   ```

3. **Simplified path cleaning** (lines 125-127):
   ```python
   # Relative path - resolve against project root
   # Remove leading slash if present (common in file:// URLs)
   clean_path = url_path.lstrip('/')
   ```

## Test Results

All test cases now pass successfully:

✅ `file://dataset/dataset1.pdf` - Works correctly (netloc as path component)
✅ `file:///dataset/dataset1.pdf` - Works correctly (standard format)
✅ `file://localhost/dataset/dataset1.pdf` - Works correctly (ignores localhost)
✅ `file://./dataset/dataset1.pdf` - Works correctly (ignores dot notation)
❌ `file://nonexistent/dataset1.pdf` - Fails gracefully with proper error message

## Impact

These fixes resolve the critical failure that prevented the use of local datasets via file:// URLs, which is essential for:
- Testing and development workflows
- Local document processing
- Offline operation capabilities
- Integration with local file systems

The DocumentProcessor now correctly handles various file:// URL formats while maintaining backward compatibility and providing clear error messages for invalid paths.