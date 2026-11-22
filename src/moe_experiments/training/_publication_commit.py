from collections.abc import Mapping
from typing import Literal

from mlflow.tracking.client import MlflowClient

from moe_experiments.training._run_status import finish_run


def commit_publication(
    *,
    client: MlflowClient,
    run_id: str,
    expected_tags: Mapping[str, str],
    run_kind: Literal["Training", "Evaluation"],
) -> None:
    """Record and confirm publication after the caller verifies its evidence.

    Args:
        client: Client connected to the run's tracking store.
        run_id: Identifier of the run to finish.
        expected_tags: Evidence tags in write order, without publication_state.
        run_kind: Run kind used in diagnostics.

    Raises:
        MlflowException: If a tag or status write or read fails in MLflow.
        RuntimeError: If the reread tags or status do not match.
    """
    tags_to_verify = {**expected_tags, "publication_state": "verified"}
    for key, value in tags_to_verify.items():
        client.set_tag(run_id=run_id, key=key, value=value, synchronous=True)

    tags = client.get_run(run_id=run_id).data.tags
    if any(tags.get(key) != value for key, value in tags_to_verify.items()):
        message = (
            "Evaluation publication tags could not be verified"
            if run_kind == "Evaluation"
            else "Publication tags could not be verified"
        )
        raise RuntimeError(message)
    finish_run(client=client, run_id=run_id, run_kind=run_kind)
