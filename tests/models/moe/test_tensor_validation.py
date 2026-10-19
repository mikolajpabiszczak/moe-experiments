import pytest
import torch

from moe_experiments.models.moe.tensor_validation import (
    share_float_dtype_and_device,
)


@pytest.mark.parametrize(
    argnames="dtype", argvalues=[torch.float32, torch.float64]
)
def test_matching_metadata_with_different_shapes(dtype: torch.dtype) -> None:
    reference = torch.full(size=(2, 3), fill_value=float("nan"), dtype=dtype)
    others = (
        torch.full(size=(), fill_value=float("inf"), dtype=dtype),
        torch.zeros(size=(1, 2, 3), dtype=dtype),
    )

    assert (
        share_float_dtype_and_device(reference=reference, others=others)
        is True
    )


@pytest.mark.parametrize(
    argnames="incompatibility",
    argvalues=["unsupported_dtype", "dtype", "device"],
)
def test_incompatible_metadata_returns_false(incompatibility: str) -> None:
    dtype = (
        torch.float16
        if incompatibility == "unsupported_dtype"
        else torch.float32
    )
    reference = torch.zeros(size=(2, 3), dtype=dtype)
    first = torch.zeros(size=(), dtype=dtype)
    second = torch.zeros(size=(1,), dtype=dtype)
    if incompatibility == "dtype":
        second = second.to(dtype=torch.float64)
    elif incompatibility == "device":
        second = torch.empty(size=(1,), dtype=dtype, device="meta")
    else:
        assert incompatibility == "unsupported_dtype"

    assert (
        share_float_dtype_and_device(
            reference=reference, others=(first, second)
        )
        is False
    )
