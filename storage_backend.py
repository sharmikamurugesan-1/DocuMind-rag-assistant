"""
DocuMind — Modular Document File Storage Abstraction.

Provides workspace-scoped upload, download, delete, existence check, and
SHA-256 integrity verification. Currently ships with LocalStorageProvider
(zero-cost, no billing). Cloud object storage providers (e.g. Firebase Cloud
Storage) require Blaze billing for new projects and are intentionally NOT enabled.
"""

import os
import shutil
import hashlib
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from werkzeug.utils import secure_filename


class StorageProvider(ABC):
    """Abstract workspace-scoped document blob storage interface."""

    name: str = "abstract"
    persistent_on_ephemeral_host: bool = False

    @abstractmethod
    def upload(self, workspace_id: str, stored_filename: str, source_path: str) -> Dict[str, Any]:
        """Stores source_path under workspace_id/stored_filename and returns metadata."""

    @abstractmethod
    def download_path(self, workspace_id: str, stored_filename: str) -> Optional[str]:
        """Returns a verified local readable path if present, else None."""

    @abstractmethod
    def delete(self, workspace_id: str, stored_filename: str) -> bool:
        """Deletes the stored object; returns True if deleted."""

    @abstractmethod
    def exists(self, workspace_id: str, stored_filename: str) -> bool:
        """Checks whether the stored object exists."""

    @abstractmethod
    def verify_integrity(self, workspace_id: str, stored_filename: str, expected_sha256: str) -> bool:
        """Verifies SHA-256 checksum matches expected_sha256."""


class LocalStorageProvider(StorageProvider):
    """
    Workspace-scoped local filesystem storage provider.
    Note: Durable on local/persistent disks; EPHEMERAL on Render Free (/tmp).
    """

    name = "local_filesystem"
    persistent_on_ephemeral_host = False

    def __init__(self, root_dir: str):
        self.root_dir = os.path.abspath(root_dir)
        os.makedirs(self.root_dir, exist_ok=True)

    def _safe_path(self, workspace_id: str, stored_filename: str) -> str:
        ws_dir = os.path.join(self.root_dir, secure_filename(workspace_id) or "default")
        os.makedirs(ws_dir, exist_ok=True)
        fname = secure_filename(stored_filename)
        if not fname:
            raise ValueError("Invalid storage filename.")
        full = os.path.abspath(os.path.join(ws_dir, fname))
        if not full.startswith(os.path.abspath(ws_dir) + os.sep):
            raise ValueError("Path traversal attempt blocked.")
        return full

    @staticmethod
    def sha256_file(path: str) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    def upload(self, workspace_id: str, stored_filename: str, source_path: str) -> Dict[str, Any]:
        dest = self._safe_path(workspace_id, stored_filename)
        shutil.copy2(source_path, dest)
        return {
            "provider": self.name,
            "path": dest,
            "size": os.path.getsize(dest),
            "sha256": self.sha256_file(dest),
        }

    def download_path(self, workspace_id: str, stored_filename: str) -> Optional[str]:
        dest = self._safe_path(workspace_id, stored_filename)
        return dest if os.path.isfile(dest) else None

    def delete(self, workspace_id: str, stored_filename: str) -> bool:
        dest = self._safe_path(workspace_id, stored_filename)
        if os.path.isfile(dest):
            os.remove(dest)
            return True
        return False

    def exists(self, workspace_id: str, stored_filename: str) -> bool:
        dest = self._safe_path(workspace_id, stored_filename)
        return os.path.isfile(dest)

    def verify_integrity(self, workspace_id: str, stored_filename: str, expected_sha256: str) -> bool:
        dest = self.download_path(workspace_id, stored_filename)
        if not dest or not expected_sha256:
            return False
        return self.sha256_file(dest).lower() == expected_sha256.lower()
