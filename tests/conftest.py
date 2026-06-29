"""
Pytest configuration and fixtures
"""

import pytest
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture(scope="session")
def sample_pdf_path():
    """Get sample PDF path for testing"""
    return Path(__file__).parent / "data" / "sample.pdf"


@pytest.fixture
def cleanup_temp_files():
    """Cleanup temporary test files"""
    files_to_cleanup = []
    yield files_to_cleanup
    
    for f in files_to_cleanup:
        if Path(f).exists():
            Path(f).unlink()


# Markers for test organization

def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
    config.addinivalue_line(
        "markers", "unit: marks tests as unit tests"
    )
