import pytest
import torch


def test_device_fixture_honors_requested_device(
    device: torch.device, request: pytest.FixtureRequest
) -> None:
    # The fixture must honour --device; otherwise a GPU run could silently
    # test the CPU.
    assert device.type == request.config.getoption(name="--device")

    tensor = torch.zeros(size=(1,), device=device)
    assert tensor.device.type == device.type
