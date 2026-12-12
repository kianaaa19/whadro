import pytest

from whadro import tools


@pytest.fixture(autouse=True)
def _clean_sessions():
    tools.clear_sessions()
    yield
    tools.clear_sessions()
