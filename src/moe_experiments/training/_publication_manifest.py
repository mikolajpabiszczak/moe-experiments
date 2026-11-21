import json
from pathlib import PurePosixPath
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

CONFIG_ARTIFACT: Final = "config/resolved.json"
FINGERPRINT_ARTIFACT: Final = "fingerprint/inputs.json"
BEST_RECORD_ARTIFACT: Final = "recovery/best.json"
LATEST_RECORD_ARTIFACT: Final = "recovery/latest.json"
COMPLETION_ARTIFACT: Final = "recovery/completion.json"
MANIFEST_ARTIFACT: Final = "publication/manifest.json"

_REQUIRED: Final = frozenset(
    {
        CONFIG_ARTIFACT,
        FINGERPRINT_ARTIFACT,
        BEST_RECORD_ARTIFACT,
        LATEST_RECORD_ARTIFACT,
        COMPLETION_ARTIFACT,
    }
)


class ArtifactIdentity(BaseModel):
    """Digest and size of a file included in training publication."""

    model_config = ConfigDict(strict=True, extra="forbid")

    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    bytes: int = Field(gt=0)


class PublicationManifest(BaseModel):
    """Schema-version-1 inventory of the other published training artifacts."""

    model_config = ConfigDict(strict=True, extra="forbid")

    schema_version: int = Field(ge=1, le=1)
    run_id: str
    files: dict[str, ArtifactIdentity]

    def encode(self) -> str:
        """Encode using the existing manifest format.

        Returns:
            Sorted JSON text used for publication and digesting.
        """
        return json.dumps(obj=self.model_dump(mode="json"), sort_keys=True)

    def validate_checkpoints(self, *, best: str, latest: str) -> None:
        """Require the exact artifact set once Best and Latest are known.

        Args:
            best: Validated Best checkpoint artifact path.
            latest: Validated Latest checkpoint artifact path.

        Raises:
            ValueError: If manifest entries do not match the recovery records.
        """
        if set(self.files) != _REQUIRED | {best, latest}:
            raise ValueError(
                "Published manifest does not match recovery records"
            )


def parse_manifest_for_download(
    *, data: object, run_id: str
) -> PublicationManifest:
    """Validate run ownership and artifact paths before file downloads.

    Args:
        data: Decoded manifest JSON object.
        run_id: Run expected to own the manifest.

    Returns:
        Manifest that can be used to locate files.

    Raises:
        ValueError: If the manifest is invalid or belongs to another run.
    """
    manifest = PublicationManifest.model_validate(obj=data)
    if manifest.run_id != run_id:
        raise ValueError("Published manifest belongs to another run")
    for artifact in manifest.files:
        path = PurePosixPath(artifact)
        if (
            str(object=path) != artifact
            or "\\" in artifact
            or path.is_absolute()
            or ".." in path.parts
            or len(path.parts) != 2
            or path.parts[0]
            not in {"config", "fingerprint", "recovery", "checkpoints"}
        ):
            raise ValueError(
                "Published manifest contains an unsafe artifact path"
            )
    # The exact checkpoint names are only known after reading the records.
    if (
        not _REQUIRED.issubset(manifest.files)
        or len(manifest.files) != len(_REQUIRED) + 2
    ):
        raise ValueError("Published manifest lacks the required artifact set")
    return manifest
