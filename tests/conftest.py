import pytest

from jev_dna import ASSETS
from jev_dna.segment import segment


@pytest.fixture(scope="session")
def seg():
    return segment(ASSETS / "challenge.jpg")
