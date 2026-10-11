import math

import pytest
import torch

from moe_experiments.training.loss import classification_loss


@pytest.mark.parametrize(argnames="seed", argvalues=[0, 1, 2])
@pytest.mark.parametrize(argnames="num_classes", argvalues=[1, 5])
@pytest.mark.parametrize(argnames="epsilon", argvalues=[0.0, 0.1, 1.0])
@pytest.mark.parametrize(argnames="scale", argvalues=[1.0, 1000.0])
def test_smoothed_loss_and_gradient(
    device: torch.device,
    seed: int,
    num_classes: int,
    epsilon: float,
    scale: float,
) -> None:
    torch.manual_seed(seed=seed)
    logits = torch.randn(
        size=(4, num_classes), device=device, requires_grad=True
    )
    with torch.no_grad():
        logits.mul_(other=scale)
    targets = torch.arange(end=4, device=device) % num_classes
    distribution = torch.full_like(
        input=logits, fill_value=epsilon / num_classes
    )
    distribution[torch.arange(end=4, device=device), targets] += 1.0 - epsilon
    expected = -(distribution * logits.log_softmax(dim=-1)).sum(dim=-1).mean()
    expected_gradient = (logits.detach().softmax(dim=-1) - distribution) / 4.0

    actual = classification_loss(
        logits=logits, targets=targets, label_smoothing=epsilon
    )
    assert actual.shape == ()
    assert torch.isfinite(input=actual)
    torch.testing.assert_close(actual=actual, expected=expected)
    actual.backward()
    assert logits.grad is not None
    assert torch.isfinite(input=logits.grad).all()
    torch.testing.assert_close(actual=logits.grad, expected=expected_gradient)
    if epsilon == 0.0:
        ordinary = torch.nn.functional.cross_entropy(
            input=logits, target=targets
        )
        torch.testing.assert_close(
            actual=actual, expected=ordinary, rtol=0.0, atol=0.0
        )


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

    actual = classification_loss(
        logits=logits, targets=targets, label_smoothing=0.0
    )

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

    actual = classification_loss(
        logits=logits, targets=targets, label_smoothing=0.0
    )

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

    actual = classification_loss(
        logits=logits, targets=targets, label_smoothing=0.0
    )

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

    actual = classification_loss(
        logits=logits, targets=targets, label_smoothing=0.0
    )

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

    loss = classification_loss(
        logits=logits, targets=targets, label_smoothing=0.0
    )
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

    actual = classification_loss(
        logits=logits, targets=targets, label_smoothing=0.0
    )
    actual.backward()

    assert torch.isfinite(input=actual)
    torch.testing.assert_close(actual=actual, expected=expected)
    assert logits.grad is not None
    assert torch.isfinite(input=logits.grad).all()
