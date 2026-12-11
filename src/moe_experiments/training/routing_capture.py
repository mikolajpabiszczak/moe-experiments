"""Standalone routing capture command."""

import hashlib
import json
import os
import shutil
import tempfile
from itertools import pairwise
from pathlib import Path
from typing import Annotated

import torch
import typer
from loguru import logger
from mlflow.entities import Run, RunTag, ViewType
from mlflow.tracking.client import MlflowClient
from torchvision.datasets import CIFAR100

from moe_experiments.data.datamodule import CIFAR100DataModule
from moe_experiments.models.vit import ViT
from moe_experiments.training._artifact_files import (
    ArtifactIdentity,
    identify_file,
    measure_file,
    read_artifact,
)
from moe_experiments.training._durable_files import sync_directory, sync_file
from moe_experiments.training._routing_trace import (
    PENDING_TRACE_FILENAME,
    TRACE_FILENAME,
    TraceLayout,
    TraceRecorder,
    validate_trace,
)
from moe_experiments.training._run_status import record_run_failure
from moe_experiments.training.publication import (
    PublishedTraining,
    verify_published_training,
)
from moe_experiments.training.staged_evaluation import (
    _TEST_SAMPLES,
    _prepare_inference,
)
from moe_experiments.training.tracking import (
    _isolated_local_run,
    _local_store,
    _staging_workspace,
)

_PROTOCOL: str = "routing-v1"
_ARTIFACT: str = f"routing/{TRACE_FILENAME}"
_SOURCE_TAG: str = "capture_source_run_id"
_IDENTITY_TAG: str = "capture_identity_sha256"
_PREVIOUS_TAG: str = "previous_capture_run_id"

type CaptureIdentity = dict[str, str | int | bool | dict[str, str]]


def _capture_identity(
    *, published: PublishedTraining, root: Path
) -> CaptureIdentity:
    config = published.config
    test_files = [filename for filename, _ in CIFAR100.test_list]
    test_files.append(CIFAR100.meta["filename"])
    return {
        "protocol": _PROTOCOL,
        "source_run_id": published.run_id,
        "checkpoint_artifact": published.best_artifact,
        "checkpoint_sha256": published.best_sha256,
        "selected_epoch": published.best_epoch,
        "selected_global_step": published.best_global_step,
        "dataset": config.data.dataset,
        "split": "official-test",
        "dataset_sha256": {
            name: measure_file(path=root / CIFAR100.base_folder / name)[0]
            for name in test_files
        },
        "seed": config.seed,
        "device": config.runtime.device,
        "precision": config.runtime.precision,
        "batch_size": config.data.batch_size,
        "deterministic": "warn",
        "benchmark": False,
    }


def _matching_attempts(
    *, client: MlflowClient, source: Run, digest: str
) -> list[Run]:
    attempts: list[Run] = []
    token: str | None = None
    while True:
        page = client.search_runs(
            experiment_ids=[source.info.experiment_id],
            filter_string=(
                f"tags.{_SOURCE_TAG} = '{source.info.run_id}' AND "
                f"tags.{_IDENTITY_TAG} = '{digest}'"
            ),
            run_view_type=ViewType.ALL,
            page_token=token,
        )
        attempts.extend(page)
        token = page.token
        if token is None:
            break

    attempts.sort(key=lambda run: int(run.data.tags["capture_attempt"]))
    for number, attempt in enumerate(attempts, start=1):
        tags = attempt.data.tags
        if (
            attempt.info.lifecycle_stage != "active"
            or tags.get("mlflow.parentRunId") != source.info.run_id
            or tags.get("capture_protocol") != _PROTOCOL
            or tags.get("capture_attempt") != str(object=number)
        ):
            raise ValueError("Routing capture history requires inspection")
    if attempts and _PREVIOUS_TAG in attempts[0].data.tags:
        raise ValueError("First routing capture attempt has a predecessor")
    for previous, attempt in pairwise(attempts):
        if (
            attempt.data.tags.get(_PREVIOUS_TAG) != previous.info.run_id
            or previous.info.status not in ("FAILED", "KILLED")
            or previous.data.tags.get("publication_state") != "pending"
        ):
            raise ValueError("Routing capture attempt history is inconsistent")
    return attempts


def _trace_metadata(
    *, attempt: Run, identity: CaptureIdentity
) -> dict[str, object]:
    return {
        "capture_run_id": attempt.info.run_id,
        "capture_identity": identity,
        "attempt": int(attempt.data.tags["capture_attempt"]),
        _PREVIOUS_TAG: attempt.data.tags.get(_PREVIOUS_TAG),
    }


def _evidence_tags(*, evidence: ArtifactIdentity) -> dict[str, str]:
    return {
        "trace_sha256": evidence.sha256,
        "trace_bytes": str(object=evidence.bytes),
    }


def _read_published(
    *,
    client: MlflowClient,
    attempt: Run,
    temporary: Path,
    metadata: dict[str, object],
    layout: TraceLayout,
) -> ArtifactIdentity:
    path, evidence = read_artifact(
        client=client,
        run_id=attempt.info.run_id,
        artifact=_ARTIFACT,
        destination=Path(tempfile.mkdtemp(dir=temporary)),
    )
    if any(
        attempt.data.tags.get(key) != value
        for key, value in _evidence_tags(evidence=evidence).items()
    ):
        raise ValueError("Published routing trace evidence does not match")
    validate_trace(path=path, metadata=metadata, layout=layout)
    return evidence


def _finish_publication(
    *,
    client: MlflowClient,
    run_id: str,
    workspace: Path,
    evidence: ArtifactIdentity,
) -> None:
    tags = {
        **_evidence_tags(evidence=evidence),
        "publication_state": "verified",
    }
    client.set_tag(
        run_id=run_id,
        key="publication_state",
        value="verified",
        synchronous=True,
    )
    published = client.get_run(run_id=run_id)
    if any(
        published.data.tags.get(key) != value for key, value in tags.items()
    ):
        raise RuntimeError(
            "Routing capture publication tags could not be verified"
        )
    client.set_terminated(run_id=run_id, status="FINISHED")
    if client.get_run(run_id=run_id).info.status != "FINISHED":
        raise RuntimeError("Routing capture run status could not be verified")
    _remove_workspace(workspace=workspace)


def _remove_workspace(*, workspace: Path) -> None:
    if workspace.exists():
        shutil.rmtree(path=workspace)
        sync_directory(path=workspace.parent)


def _publish_staged(
    *,
    client: MlflowClient,
    run_id: str,
    workspace: Path,
    temporary: Path,
    evidence: ArtifactIdentity,
) -> None:
    # Pin the complete bundle before uploading so the published bytes are
    # recoverable even if staging is lost after the upload.
    client.log_batch(
        run_id=run_id,
        tags=[
            RunTag(key=key, value=value)
            for key, value in _evidence_tags(evidence=evidence).items()
        ],
        synchronous=True,
    )
    client.log_artifact(
        run_id=run_id,
        local_path=str(object=workspace / TRACE_FILENAME),
        artifact_path="routing",
    )
    _, readback = read_artifact(
        client=client,
        run_id=run_id,
        artifact=_ARTIFACT,
        destination=Path(tempfile.mkdtemp(dir=temporary)),
    )
    if readback != evidence:
        raise ValueError(
            "Published routing trace failed readback verification"
        )
    _finish_publication(
        client=client, run_id=run_id, workspace=workspace, evidence=evidence
    )


def _recover_publication(
    *,
    client: MlflowClient,
    attempt: Run,
    workspace: Path,
    temporary: Path,
    metadata: dict[str, object],
    layout: TraceLayout,
    retry_inference: bool,
) -> bool:
    run_id = attempt.info.run_id
    for filename in (TRACE_FILENAME, PENDING_TRACE_FILENAME):
        staged = workspace / filename
        if staged.is_symlink():
            raise ValueError("Staged routing trace must not be a symlink")
        if not staged.exists():
            continue
        try:
            evidence = identify_file(path=staged)
            validate_trace(path=staged, metadata=metadata, layout=layout)
            if any(
                attempt.data.tags.get(key, value) != value
                for key, value in _evidence_tags(evidence=evidence).items()
            ):
                raise ValueError(
                    "Staged routing trace differs from pinned evidence"
                )
        except ValueError as error:
            logger.warning(
                "Invalid staged routing trace for {}: {}", run_id, error
            )
            continue
        if retry_inference:
            raise ValueError(
                "A complete staged trace exists; omit --retry-inference"
            )
        if filename == PENDING_TRACE_FILENAME:
            # The prior process may have stopped between saving and renaming.
            sync_file(path=staged)
            os.replace(src=staged, dst=workspace / TRACE_FILENAME)
            sync_directory(path=workspace)
        _publish_staged(
            client=client,
            run_id=run_id,
            workspace=workspace,
            temporary=temporary,
            evidence=evidence,
        )
        return True

    if any(
        file.path == _ARTIFACT
        for file in client.list_artifacts(run_id=run_id, path="routing")
    ):
        try:
            evidence = _read_published(
                client=client,
                attempt=attempt,
                temporary=temporary,
                metadata=metadata,
                layout=layout,
            )
        except ValueError as error:
            logger.warning(
                "Invalid published routing trace for {}: {}", run_id, error
            )
        else:
            if retry_inference:
                raise ValueError(
                    "A complete published trace exists; omit --retry-inference"
                )
            _finish_publication(
                client=client,
                run_id=run_id,
                workspace=workspace,
                evidence=evidence,
            )
            return True
    return False


def _stage_inference(
    *,
    model: ViT,
    data: CIFAR100DataModule,
    device: torch.device,
    batch_size: int,
    layout: TraceLayout,
    workspace: Path,
    metadata: dict[str, object],
) -> None:
    model.eval()
    recorder = TraceRecorder(layout=layout)
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    benchmark = torch.backends.cudnn.benchmark
    remaining = layout.sample_count
    try:
        # Match the saved float32 test policy without invoking test_step.
        torch.use_deterministic_algorithms(mode=True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        with torch.inference_mode():
            for images, labels in data.test_dataloader():
                expected = min(batch_size, remaining)
                if expected <= 0 or labels.shape[0] != expected:
                    raise ValueError(
                        "Routing capture got an unexpected test batch size"
                    )
                _, traces = model.forward_with_routing_trace(
                    x=images.to(device=device)
                )
                recorder.append(labels=labels, traces=traces)
                remaining -= expected
    except BaseException:
        logger.info(
            "Routing capture stopped after {} fully recorded test examples",
            layout.sample_count - remaining,
        )
        raise
    finally:
        torch.use_deterministic_algorithms(
            mode=deterministic, warn_only=warn_only
        )
        torch.backends.cudnn.benchmark = benchmark
    recorder.write(workspace=workspace, metadata=metadata)


def _new_capture(
    *,
    client: MlflowClient,
    source: Run,
    directory: Path,
    artifact_root: Path,
    temporary: Path,
    root: Path,
    published: PublishedTraining,
    identity: CaptureIdentity,
    digest: str,
    layout: TraceLayout,
    previous: Run | None,
) -> str:
    # Preflight the device, data and checkpoint before creating an attempt.
    module, data = _prepare_inference(published=published, root=root)
    number = 1
    tags = {
        "mlflow.parentRunId": source.info.run_id,
        _SOURCE_TAG: source.info.run_id,
        _IDENTITY_TAG: digest,
        "capture_protocol": _PROTOCOL,
        "publication_state": "pending",
        "checkpoint_artifact": published.best_artifact,
        "checkpoint_sha256": published.best_sha256,
    }
    if previous is not None:
        previous_id = previous.info.run_id
        if previous.info.status == "RUNNING":
            client.set_terminated(run_id=previous_id, status="FAILED")
        number = int(previous.data.tags["capture_attempt"]) + 1
        tags[_PREVIOUS_TAG] = previous_id
        logger.info(
            "Retrying routing capture after incomplete attempt {}; "
            "that attempt may have made a partial test-set pass",
            previous_id,
        )
    tags["capture_attempt"] = str(object=number)
    attempt = client.create_run(
        experiment_id=source.info.experiment_id,
        run_name=f"{published.config.name}-routing",
        tags=tags,
    )
    run_id = attempt.info.run_id
    try:
        _isolated_local_run(
            client=client, artifact_root=artifact_root, run_id=run_id
        )
        workspace = _staging_workspace(directory=directory, run_id=run_id)
        workspace.mkdir(parents=True)
        sync_directory(path=workspace.parent)
        staged = workspace / TRACE_FILENAME
        metadata = _trace_metadata(attempt=attempt, identity=identity)
        _stage_inference(
            model=module.model,
            data=data,
            device=torch.device(device=published.config.runtime.device),
            batch_size=published.config.data.batch_size,
            layout=layout,
            workspace=workspace,
            metadata=metadata,
        )
        validate_trace(path=staged, metadata=metadata, layout=layout)
        _publish_staged(
            client=client,
            run_id=run_id,
            workspace=workspace,
            temporary=temporary,
            evidence=identify_file(path=staged),
        )
    except BaseException as error:
        record_run_failure(
            client=client,
            run_id=run_id,
            interrupted=isinstance(error, KeyboardInterrupt),
        )
        raise
    return run_id


def _reuse_or_recover(
    *,
    client: MlflowClient,
    attempt: Run,
    directory: Path,
    artifact_root: Path,
    temporary: Path,
    identity: CaptureIdentity,
    layout: TraceLayout,
    confirm_not_running: bool,
    retry_inference: bool,
) -> bool:
    run_id = attempt.info.run_id
    _isolated_local_run(
        client=client, artifact_root=artifact_root, run_id=run_id
    )
    metadata = _trace_metadata(attempt=attempt, identity=identity)
    state = attempt.data.tags.get("publication_state")
    if attempt.info.status == "FINISHED":
        if state != "verified":
            raise ValueError(
                f"Finished routing capture {run_id} lacks verification"
            )
        _read_published(
            client=client,
            attempt=attempt,
            temporary=temporary,
            metadata=metadata,
            layout=layout,
        )
        if retry_inference:
            raise ValueError("A verified routing capture cannot be retried")
        if confirm_not_running:
            workspace = _staging_workspace(directory=directory, run_id=run_id)
            _remove_workspace(workspace=workspace)
        return True
    if not confirm_not_running:
        raise ValueError(
            f"Routing capture {run_id} is incomplete; inspect it and use "
            "--confirm-not-running when it is inactive"
        )
    if attempt.info.status not in (
        "RUNNING",
        "FAILED",
        "KILLED",
    ) or state not in ("pending", "verified"):
        raise ValueError(f"Routing capture {run_id} has invalid attempt state")

    workspace = _staging_workspace(directory=directory, run_id=run_id)
    try:
        if _recover_publication(
            client=client,
            attempt=attempt,
            workspace=workspace,
            temporary=temporary,
            metadata=metadata,
            layout=layout,
            retry_inference=retry_inference,
        ):
            return True
    except BaseException as error:
        record_run_failure(
            client=client,
            run_id=run_id,
            interrupted=isinstance(error, KeyboardInterrupt),
        )
        raise
    if state == "verified":
        raise ValueError(
            f"Verified routing capture {run_id} requires inspection"
        )
    if not retry_inference:
        raise ValueError(
            f"Routing capture {run_id} has no verifiable complete trace; "
            "use --retry-inference to request a new pass"
        )
    return False


def capture_routing(
    *,
    tracking_directory: Annotated[
        Path, typer.Option("--tracking-dir", help="Local tracking directory.")
    ],
    run_id: Annotated[
        str, typer.Option("--run-id", help="Successful staged training run.")
    ],
    root: Annotated[Path, typer.Option(help="Prepared CIFAR-100 root.")],
    confirm_not_running: Annotated[
        bool, typer.Option(help="Confirm the previous attempt is inactive.")
    ] = False,
    retry_inference: Annotated[
        bool, typer.Option(help="Explicitly repeat an incomplete capture.")
    ] = False,
) -> None:
    """Capture routing from a training run's Best checkpoint.

    Args:
        tracking_directory: Local directory containing the tracking store.
        run_id: Successful staged training run ID.
        root: Prepared dataset root.
        confirm_not_running: Owner confirmation that the attempt is inactive.
        retry_inference: Request a new pass when no complete trace survives.

    Raises:
        ValueError: If the source, evidence or retry request is invalid.
        OSError: If data, tracking or staging files cannot be accessed.
        RuntimeError: If execution, checkpoint loading or publication fails.
        MlflowException: If tracking or artifact operations fail.
    """
    if retry_inference and not confirm_not_running:
        raise ValueError("--retry-inference requires --confirm-not-running")
    directory, client, artifact_root = _local_store(
        tracking_directory=tracking_directory
    )
    with tempfile.TemporaryDirectory(
        dir=directory, prefix=".routing-"
    ) as name:
        temporary = Path(name)
        published = verify_published_training(
            tracking_directory=directory,
            run_id=run_id,
            destination=temporary,
        )
        config = published.config.model
        moe = config.moe
        if moe is None or moe.routing_mode != "top_k":
            raise ValueError("Routing capture requires a discrete top-k model")
        layout = TraceLayout(
            sample_count=_TEST_SAMPLES,
            num_layers=config.num_layers,
            tokens_per_image=1 + (config.image_size // config.patch_size) ** 2,
            top_k=moe.top_k,
            num_experts=moe.num_experts,
            num_classes=config.num_classes,
        )
        source = client.get_run(run_id=run_id)
        identity = _capture_identity(published=published, root=root)
        digest = hashlib.sha256(
            json.dumps(
                obj=identity, sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest()
        attempts = _matching_attempts(
            client=client, source=source, digest=digest
        )
        previous = attempts[-1] if attempts else None
        if previous is None and confirm_not_running:
            raise ValueError("No matching routing capture attempt to recover")
        if previous is not None and _reuse_or_recover(
            client=client,
            attempt=previous,
            directory=directory,
            artifact_root=artifact_root,
            temporary=temporary,
            identity=identity,
            layout=layout,
            confirm_not_running=confirm_not_running,
            retry_inference=retry_inference,
        ):
            capture_id = previous.info.run_id
        else:
            capture_id = _new_capture(
                client=client,
                source=source,
                directory=directory,
                artifact_root=artifact_root,
                temporary=temporary,
                root=root,
                published=published,
                identity=identity,
                digest=digest,
                layout=layout,
                previous=previous,
            )
    logger.info(
        "Verified routing capture run {} for source {}", capture_id, run_id
    )
