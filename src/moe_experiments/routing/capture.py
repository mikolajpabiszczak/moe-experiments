"""Standalone routing capture command."""

import hashlib
import os
import tempfile
from pathlib import Path

import torch
from loguru import logger
from mlflow.entities import Run, ViewType
from torchvision.datasets import CIFAR100

from moe_experiments.data.datamodule import CIFAR100DataModule
from moe_experiments.evaluation.inference import prepare_inference
from moe_experiments.models.vit import ViT
from moe_experiments.routing.trace import (
    PENDING_TRACE_FILENAME,
    TRACE_FILENAME,
    LoadedTrace,
    TraceLayout,
    TraceRecorder,
    load_trace_file,
    validate_trace,
)
from moe_experiments.tracking import (
    ArtifactIdentity,
    ArtifactPublisher,
    LocalStore,
    canonical_json_bytes,
    failure_guard,
    file_identity,
    measure_file,
    sync_directory,
    sync_file,
)
from moe_experiments.tracking.files import JsonValue
from moe_experiments.training.published import (
    PublishedTraining,
    verify_published_training,
)

_PROTOCOL: str = "routing-v1"
_TEST_SAMPLES: int = 10000
_ARTIFACT: str = f"routing/{TRACE_FILENAME}"
_SOURCE_TAG: str = "capture_source_run_id"
_IDENTITY_TAG: str = "capture_identity_sha256"
_PREVIOUS_TAG: str = "previous_capture_run_id"

type CaptureIdentity = dict[str, JsonValue]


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
    *, store: LocalStore, source: Run, digest: str
) -> list[Run]:
    attempts = store.search_runs(
        experiment_ids=[source.info.experiment_id],
        filter_string=(
            f"tags.{_SOURCE_TAG} = '{source.info.run_id}' AND "
            f"tags.{_IDENTITY_TAG} = '{digest}'"
        ),
        run_view_type=ViewType.ALL,
    )
    attempts = store.validate_attempt_chain(
        attempts=attempts,
        attempt_tag="capture_attempt",
        previous_tag=_PREVIOUS_TAG,
    )
    for attempt in attempts:
        tags = attempt.data.tags
        if (
            tags.get("mlflow.parentRunId") != source.info.run_id
            or tags.get("capture_protocol") != _PROTOCOL
        ):
            raise ValueError("Routing capture history requires inspection")
    for previous in attempts[:-1]:
        if (
            previous.info.status not in ("FAILED", "KILLED")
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
    publisher: ArtifactPublisher,
    attempt: Run,
    temporary: Path,
    metadata: dict[str, object],
    layout: TraceLayout,
) -> ArtifactIdentity:
    tags = attempt.data.tags
    evidence = ArtifactIdentity(
        sha256=tags.get("trace_sha256", ""),
        bytes=int(tags.get("trace_bytes", -1)),
    )
    destination = Path(tempfile.mkdtemp(dir=temporary, prefix="routing-read-"))
    path = Path(
        publisher.store.client.download_artifacts(
            run_id=attempt.info.run_id,
            path=_ARTIFACT,
            dst_path=str(object=destination),
        )
    )
    if path.is_symlink() or not path.is_file():
        raise ValueError("Published routing trace is not a regular file")
    if file_identity(path=path) != evidence:
        raise ValueError("Published routing trace evidence does not match")
    validate_trace(path=path, metadata=metadata, layout=layout)
    return evidence


def _finish_publication(
    *,
    publisher: ArtifactPublisher,
    run_id: str,
    evidence: ArtifactIdentity,
) -> None:
    publisher.commit(
        run_id=run_id,
        evidence_tags=_evidence_tags(evidence=evidence),
        run_kind="Routing capture",
    )


def _publish_staged(
    *,
    publisher: ArtifactPublisher,
    run_id: str,
    workspace: Path,
    evidence: ArtifactIdentity,
) -> None:
    # Pin the complete bundle before uploading so the published bytes are
    # recoverable even if staging is lost after the upload.
    for key, value in _evidence_tags(evidence=evidence).items():
        publisher.store.client.set_tag(
            run_id=run_id, key=key, value=value, synchronous=True
        )
    identities = publisher.publish(
        run_id=run_id, files={_ARTIFACT: workspace / TRACE_FILENAME}
    )
    if identities[_ARTIFACT] != evidence:
        raise ValueError("Published routing trace identity changed")
    _finish_publication(publisher=publisher, run_id=run_id, evidence=evidence)


def _recover_publication(
    *,
    publisher: ArtifactPublisher,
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
            evidence = file_identity(path=staged)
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
            publisher=publisher,
            run_id=run_id,
            workspace=workspace,
            evidence=evidence,
        )
        return True

    if any(
        file.path == _ARTIFACT
        for file in publisher.store.client.list_artifacts(
            run_id=run_id, path="routing"
        )
    ):
        try:
            evidence = _read_published(
                publisher=publisher,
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
                publisher=publisher, run_id=run_id, evidence=evidence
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
    store: LocalStore,
    publisher: ArtifactPublisher,
    source: Run,
    root: Path,
    published: PublishedTraining,
    identity: CaptureIdentity,
    digest: str,
    layout: TraceLayout,
    previous: Run | None,
) -> str:
    # Preflight the device, data and checkpoint before creating an attempt.
    module, data = prepare_inference(published=published, root=root)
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
            store.client.set_terminated(run_id=previous_id, status="FAILED")
        number = int(previous.data.tags["capture_attempt"]) + 1
        tags[_PREVIOUS_TAG] = previous_id
        logger.info(
            "Retrying routing capture after incomplete attempt {}; "
            "that attempt may have made a partial test-set pass",
            previous_id,
        )
    tags["capture_attempt"] = str(object=number)
    attempt = store.client.create_run(
        experiment_id=source.info.experiment_id,
        run_name=f"{published.config.name}-routing",
        tags=tags,
    )
    run_id = attempt.info.run_id
    with failure_guard(client=store.client, run_id=run_id):
        store.isolated_run(run_id=run_id)
        workspace = store.create_workspace(run_id=run_id)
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
            publisher=publisher,
            run_id=run_id,
            workspace=workspace,
            evidence=file_identity(path=staged),
        )
    return run_id


def _reuse_or_recover(
    *,
    store: LocalStore,
    publisher: ArtifactPublisher,
    attempt: Run,
    temporary: Path,
    identity: CaptureIdentity,
    layout: TraceLayout,
    confirm_not_running: bool,
    retry_inference: bool,
) -> bool:
    run_id = attempt.info.run_id
    store.isolated_run(run_id=run_id)
    metadata = _trace_metadata(attempt=attempt, identity=identity)
    state = attempt.data.tags.get("publication_state")
    if attempt.info.status == "FINISHED":
        if state != "verified":
            raise ValueError(
                f"Finished routing capture {run_id} lacks verification"
            )
        _read_published(
            publisher=publisher,
            attempt=attempt,
            temporary=temporary,
            metadata=metadata,
            layout=layout,
        )
        if retry_inference:
            raise ValueError("A verified routing capture cannot be retried")
        if confirm_not_running:
            store.remove_workspace(run_id=run_id)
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

    workspace = store.workspace(run_id=run_id)
    with failure_guard(client=store.client, run_id=run_id):
        if _recover_publication(
            publisher=publisher,
            attempt=attempt,
            workspace=workspace,
            temporary=temporary,
            metadata=metadata,
            layout=layout,
            retry_inference=retry_inference,
        ):
            return True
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
    tracking_directory: Path,
    run_id: str,
    root: Path,
    confirm_not_running: bool = False,
    retry_inference: bool = False,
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
    store = LocalStore(directory=tracking_directory)
    publisher = ArtifactPublisher(store=store)
    with tempfile.TemporaryDirectory(
        dir=store.directory, prefix=".routing-"
    ) as name:
        temporary = Path(name)
        published = verify_published_training(
            tracking_directory=store.directory,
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
        source = store.client.get_run(run_id=run_id)
        identity = _capture_identity(published=published, root=root)
        digest = hashlib.sha256(
            canonical_json_bytes(payload=identity)
        ).hexdigest()
        attempts = _matching_attempts(
            store=store, source=source, digest=digest
        )
        previous = attempts[-1] if attempts else None
        if previous is None and confirm_not_running:
            raise ValueError("No matching routing capture attempt to recover")
        if previous is not None and _reuse_or_recover(
            store=store,
            publisher=publisher,
            attempt=previous,
            temporary=temporary,
            identity=identity,
            layout=layout,
            confirm_not_running=confirm_not_running,
            retry_inference=retry_inference,
        ):
            capture_id = previous.info.run_id
        else:
            capture_id = _new_capture(
                store=store,
                publisher=publisher,
                source=source,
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


def load_verified_capture(
    *, tracking_directory: Path, capture_run_id: str
) -> LoadedTrace:
    """Load and verify a published routing capture run without inference.

    Args:
        tracking_directory: Local directory containing the tracking store.
        capture_run_id: MLflow run ID of a FINISHED verified capture run.

    Returns:
        Validated ``LoadedTrace`` decoded from the verified artifact.

    Raises:
        ValueError: If the run is missing, incomplete, unverified or tampered.
        OSError: If tracking or artifact files cannot be accessed.
        MlflowException: If MLflow tracking operations fail.
    """
    store = LocalStore(directory=tracking_directory, create=False)
    attempt = store.client.get_run(run_id=capture_run_id)
    tags = attempt.data.tags
    if (
        attempt.info.status != "FINISHED"
        or tags.get("publication_state") != "verified"
        or tags.get("capture_protocol") != _PROTOCOL
        or not tags.get("capture_source_run_id")
    ):
        raise ValueError("Routing capture is not a verified FINISHED capture")
    expected = ArtifactIdentity(
        sha256=tags.get("trace_sha256", ""),
        bytes=int(tags.get("trace_bytes", -1)),
    )
    with tempfile.TemporaryDirectory(
        dir=store.directory, prefix=".routing-analysis-"
    ) as name:
        destination = Path(name)
        path = Path(
            store.client.download_artifacts(
                run_id=capture_run_id,
                path=_ARTIFACT,
                dst_path=str(destination),
            )
        )
        if path.is_symlink() or not path.is_file():
            raise ValueError("Published routing trace is not a regular file")
        if file_identity(path=path) != expected:
            raise ValueError("Published routing trace evidence does not match")
        trace = load_trace_file(path=path)
        if trace.capture_run_id != capture_run_id:
            raise ValueError(
                "Routing trace capture run identity does not match"
            )
        if trace.source_run_id != tags.get("capture_source_run_id"):
            raise ValueError(
                "Routing trace source run identity does not match"
            )
        return trace
