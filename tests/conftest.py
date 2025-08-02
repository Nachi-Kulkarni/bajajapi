import sys
import os
from pathlib import Path

# Add the project root and src directory to Python path
project_root = Path(__file__).parent.parent
src_path = project_root / "src"

# Add paths to sys.path if not already present
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

# Set environment variables for testing
os.environ.setdefault("ENVIRONMENT", "testing")
os.environ.setdefault("LOG_LEVEL", "INFO")

# Import pytest fixtures if needed
import pytest

@pytest.fixture(scope="session")
def test_environment():
    """Fixture to set up test environment"""
    return "testing"

@pytest.fixture(scope="session")
def project_root_path():
    """Fixture to provide project root path"""
    return project_root

@pytest.fixture(scope="session")
def src_path_fixture():
    """Fixture to provide src directory path"""
    return src_path