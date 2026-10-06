import math

import pytest
import torch

from moe_experiments.training.loss import classification_loss


def test_loss_matches_hand_calculated_probabilities(
    device: torch.device,
) -> None:
    logits = torch.tensor(
        data=[
            [math.log(1.0), math.log(2.0), math.log(3.0)],
            [math.log(4.0), math.log(1.0), math.log(5.0)],
        ],
        device=device,
    )
    targets = torch.tensor(data=[1, 2], device=device)
    # Correct-class probabilities are 2/6 and 5/10.
    expected = torch.tensor(
        data=(math.log(3.0) + math.log(2.0)) / 2.0, device=device
    )

    actual = classification_loss(logits=logits, targets=targets)

    torch.testing.assert_close(actual=actual, expected=expected)


@pytest.mark.parametrize(argnames="seed", argvalues=[0, 1, 2])
def test_loss_matches_independent_log_sum_exp(
    device: torch.device, seed: int
) -> None:
    torch.manual_seed(seed=seed)
    logits = torch.randn(size=(4, 5), device=device)
    targets = torch.tensor(data=[0, 3, 1, 4], device=device)
    losses: list[float] = []
    for row, target in zip(
        logits.detach().cpu().tolist(),
        targets.cpu().tolist(),
        strict=True,
    ):
        maximum = max(row)
        log_partition = maximum + math.log(
            sum(math.exp(value - maximum) for value in row)
        )
        losses.append(log_partition - row[target])
    expected = torch.tensor(data=sum(losses) / len(losses), device=device)

    actual = classification_loss(logits=logits, targets=targets)

    torch.testing.assert_close(actual=actual, expected=expected)


@pytest.mark.parametrize(
    argnames=("batch_size", "num_classes"),
    argvalues=[(1, 2), (3, 5), (4, 100)],
)
def test_loss_is_scalar(
    device: torch.device, batch_size: int, num_classes: int
) -> None:
    torch.manual_seed(seed=0)
    logits = torch.randn(size=(batch_size, num_classes), device=device)
    targets = torch.zeros(size=(batch_size,), dtype=torch.int64, device=device)

    actual = classification_loss(logits=logits, targets=targets)

    assert actual.shape == ()


@pytest.mark.parametrize(
    argnames=("batch_size", "num_classes"),
    argvalues=[(1, 2), (3, 5), (4, 100)],
)
def test_uniform_logits_have_log_class_count_loss(
    device: torch.device, batch_size: int, num_classes: int
) -> None:
    logits = torch.full(
        size=(batch_size, num_classes), fill_value=7.0, device=device
    )
    targets = torch.arange(end=batch_size, device=device) % num_classes
    expected = torch.tensor(data=math.log(num_classes), device=device)

    actual = classification_loss(logits=logits, targets=targets)

    torch.testing.assert_close(actual=actual, expected=expected)


@pytest.mark.parametrize(argnames="seed", argvalues=[0, 1, 2])
def test_logits_gradient_matches_mean_cross_entropy(
    device: torch.device, seed: int
) -> None:
    torch.manual_seed(seed=seed)
    logits = torch.randn(size=(4, 5), device=device, requires_grad=True)
    targets = torch.tensor(data=[0, 3, 1, 4], device=device)
    expected = logits.detach().softmax(dim=-1)  # (B, N)
    expected[torch.arange(end=4, device=device), targets] -= 1.0
    expected /= 4.0

    loss = classification_loss(logits=logits, targets=targets)
    loss.backward()

    assert logits.grad is not None
    torch.testing.assert_close(actual=logits.grad, expected=expected)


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

    actual = classification_loss(logits=logits, targets=targets)
    actual.backward()

    assert torch.isfinite(input=actual)
    torch.testing.assert_close(actual=actual, expected=expected)
    assert logits.grad is not None
    assert torch.isfinite(input=logits.grad).all()
