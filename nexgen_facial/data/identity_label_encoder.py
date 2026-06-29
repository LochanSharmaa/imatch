"""Identity label encoder for large-scale face recognition training.

Maps string identity IDs to stable integer class labels.
Saves and loads label_encoder.json for reproducibility across runs.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class LabelEncoderError(Exception):
    """Raised when label encoding fails."""


class IdentityLabelEncoder:
    """Bijective mapping between identity_id strings and integer class labels.

    Labels are assigned deterministically (sorted order) so they are stable
    across runs when loaded from the same identity set.

    Usage:
        encoder = IdentityLabelEncoder.from_identity_list(identities)
        encoder.save("manifests/label_encoder.json")

        # Later run:
        encoder = IdentityLabelEncoder.load("manifests/label_encoder.json")
        label = encoder.encode("person_0042")
    """

    def __init__(self, identity_to_label: dict[str, int]) -> None:
        self._identity_to_label: dict[str, int] = dict(identity_to_label)
        self._label_to_identity: dict[int, str] = {
            v: k for k, v in self._identity_to_label.items()
        }
        # Validate bijectivity
        if len(self._identity_to_label) != len(self._label_to_identity):
            raise LabelEncoderError(
                "Label collision detected: multiple identities share the same integer label"
            )

    @classmethod
    def from_identity_list(cls, identities: list[str]) -> "IdentityLabelEncoder":
        """Create an encoder from a list of identity ID strings.

        Identities are sorted to guarantee deterministic label assignment.

        Args:
            identities: List of identity_id strings (may contain duplicates).

        Returns:
            IdentityLabelEncoder with sorted, deduplicated identities.

        Raises:
            LabelEncoderError: If the identity list is empty.
        """
        unique_ids = sorted(set(identities))
        if not unique_ids:
            raise LabelEncoderError("Cannot create encoder from empty identity list")
        logger.info("Building label encoder for %d identities", len(unique_ids))
        mapping = {identity: idx for idx, identity in enumerate(unique_ids)}
        return cls(mapping)

    def encode(self, identity_id: str) -> int:
        """Return the integer label for an identity_id.

        Raises:
            KeyError: If identity_id is not in the encoder.
        """
        label = self._identity_to_label.get(identity_id)
        if label is None:
            raise KeyError(
                f"Unknown identity_id: '{identity_id}'. "
                "Did you load the correct label_encoder.json?"
            )
        return label

    def decode(self, label: int) -> str:
        """Return the identity_id for an integer label.

        Raises:
            KeyError: If label is not in the encoder.
        """
        identity = self._label_to_identity.get(label)
        if identity is None:
            raise KeyError(f"Unknown label: {label}")
        return identity

    def __len__(self) -> int:
        return len(self._identity_to_label)

    def __contains__(self, identity_id: str) -> bool:
        return identity_id in self._identity_to_label

    def save(self, path: str | Path) -> str:
        """Save the encoder to a JSON file with a checksum.

        Args:
            path: Destination file path (e.g. manifests/label_encoder.json).

        Returns:
            SHA-256 hex digest of the saved file.
        """
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "num_classes": len(self._identity_to_label),
            "label_map": self._identity_to_label,
        }
        text = json.dumps(payload, indent=2, sort_keys=True)
        out_path.write_text(text, encoding="utf-8")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        checksum_path = out_path.with_suffix(".sha256")
        checksum_path.write_text(digest, encoding="utf-8")
        logger.info(
            "Saved label encoder (%d classes) to %s (sha256=%s)",
            len(self._identity_to_label),
            out_path,
            digest[:12] + "...",
        )
        return digest

    @classmethod
    def load(cls, path: str | Path) -> "IdentityLabelEncoder":
        """Load an encoder from a previously saved JSON file.

        Args:
            path: Path to label_encoder.json.

        Returns:
            IdentityLabelEncoder.

        Raises:
            FileNotFoundError: If the file does not exist.
            LabelEncoderError: If the file is malformed.
        """
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"Label encoder file not found: {in_path}")
        try:
            payload = json.loads(in_path.read_text(encoding="utf-8"))
            label_map: dict[str, int] = payload["label_map"]
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise LabelEncoderError(
                f"Malformed label encoder file {in_path}: {exc}"
            ) from exc
        # Convert keys to str, values to int
        label_map = {str(k): int(v) for k, v in label_map.items()}
        encoder = cls(label_map)
        logger.info(
            "Loaded label encoder with %d classes from %s",
            len(encoder),
            in_path,
        )
        return encoder

    def verify_no_collision(self) -> bool:
        """Return True if no two identities share a label."""
        labels = list(self._identity_to_label.values())
        return len(labels) == len(set(labels))
