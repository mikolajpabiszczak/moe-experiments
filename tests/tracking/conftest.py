import warnings
from collections.abc import Iterator

import pytest


@pytest.fixture(autouse=True)
def capture_sqlalchemy_deprecation() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            action="ignore",
            message=r".*noload.*deprecated",
            category=DeprecationWarning,
            module=r"mlflow\.store\.tracking\..*",
        )
        yield
