import pytest

from f1strategy.data.clean import add_flags
from f1strategy.data.synthetic import generate_dataset


@pytest.fixture(scope="session")
def laps():
    return generate_dataset(years=(2022, 2023), races_per_year=5, seed=11)


@pytest.fixture(scope="session")
def flagged(laps):
    return add_flags(laps)
