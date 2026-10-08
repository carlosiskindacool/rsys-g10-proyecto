import pytest

from src.data import load_dataset


@pytest.fixture(scope="session")
def data():
    return load_dataset(seed=42)
