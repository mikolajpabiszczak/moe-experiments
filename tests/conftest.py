import pytest
import torch

DEVICES: tuple[str, ...] = ("cpu", "mps", "cuda")


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--device",
        choices=DEVICES,
        default="cpu",
        help="device used by tests that take the `device` fixture",
    )


@pytest.fixture
def device(request: pytest.FixtureRequest) -> torch.device:
    name: str = request.config.getoption(name="--device")
    available = {
        "cpu": True,
        "mps": torch.backends.mps.is_available(),
        "cuda": torch.cuda.is_available(),
    }
    # Fail instead of skipping or falling back, so a missing GPU is never
    # mistaken for a passing GPU run.
    if not available[name]:
        pytest.fail(
            reason=f"--device={name} requested but not available",
            pytrace=False,
        )
    return torch.device(device=name)
