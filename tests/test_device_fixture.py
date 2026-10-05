import pytest
import torch


def test_device_fixture_computes_like_cpu(
    device: torch.device, request: pytest.FixtureRequest
) -> None:
    # The fixture must honour --device; otherwise a GPU run could silently
    # test the CPU.
    assert device.type == request.config.getoption(name="--device")

    torch.manual_seed(seed=0)
    a = torch.randn(size=(16, 16))
    b = torch.randn(size=(16, 16))

    product = a.to(device=device) @ b.to(device=device)

    assert product.device.type == device.type
    torch.testing.assert_close(actual=product.cpu(), expected=a @ b)
