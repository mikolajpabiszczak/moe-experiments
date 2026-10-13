import math

import pytest
import torch

from moe_experiments.training.loss import classification_loss


@pytest.mark.parametrize(argnames="epsilon", argvalues=[0.0, 0.1, 1.0])
def test_smoothed_loss_and_gradient(
    device: torch.device, epsilon: float
) -> None:
    probabilities = [[1 / 6, 2 / 6, 3 / 6], [4 / 10, 1 / 10, 5 / 10]]
    targets = torch.tensor(data=[1, 2], device=device)
    logits = torch.tensor(
        data=[[math.log(value) for value in row] for row in probabilities],
        device=device,
        requires_grad=True,
    )
    distribution = [
        [
            epsilon / 3.0 + (1.0 - epsilon if index == target else 0.0)
            for index in range(3)
        ]
        for target in (1, 2)
    ]
    expected_loss = (
        -sum(
            weight * math.log(probability)
            for row, weights in zip(probabilities, distribution, strict=True)
            for probability, weight in zip(row, weights, strict=True)
        )
        / 2.0
    )
    expected_gradient = torch.tensor(
        data=[
            [
                (probability - weight) / 2.0
                for probability, weight in zip(row, weights, strict=True)
            ]
            for row, weights in zip(probabilities, distribution, strict=True)
        ],
        device=device,
    )

    actual = classification_loss(
        logits=logits, targets=targets, label_smoothing=epsilon
    )

    assert actual.shape == ()
    torch.testing.assert_close(
        actual=actual,
        expected=torch.tensor(data=expected_loss, device=device),
    )
    actual.backward()
    assert logits.grad is not None
    torch.testing.assert_close(actual=logits.grad, expected=expected_gradient)


def test_large_logits_are_numerically_stable(
    device: torch.device,
) -> None:
    logits = torch.tensor(
        data=[[1000.0, 1000.0, -1000.0], [-1000.0, 1000.0, -1000.0]],
        device=device,
        requires_grad=True,
    )
    targets = torch.tensor(data=[0, 0], device=device)
    expected = torch.tensor(data=(math.log(2.0) + 2000.0) / 2.0, device=device)

    actual = classification_loss(
        logits=logits, targets=targets, label_smoothing=0.0
    )
    actual.backward()

    assert actual.shape == ()
    assert torch.isfinite(input=actual)
    torch.testing.assert_close(actual=actual, expected=expected)
    assert logits.grad is not None
    assert torch.isfinite(input=logits.grad).all()
