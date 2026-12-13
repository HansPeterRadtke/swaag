from __future__ import annotations

import json
import codecs
import hashlib
from dataclasses import asdict, dataclass
import os
from pathlib import Path
import shutil
import stat

from swaag.fsops import ensure_dir, write_text
from swaag.history_quarantine import DeletionCandidateGuard
from swaag.utils import new_id, scoped_storage_path, sha256_text, utc_now_iso


@dataclass(slots=True, frozen=True)
class TextArtifact:
    artifact_id: str
    kind: str
    path: str
    metadata_path: str
    created_at: str
    size_chars: int
    sha256: str
    size_bytes: int | None = None
    decoding_errors: str = "strict"


class TextArtifactStore:
    """Durable exact text artifacts scoped to a single agent session."""

    def __init__(self, sessions_root: Path, session_id: str):
        self.sessions_root = Path(sessions_root).expanduser().resolve()
        self._deletion_guard = DeletionCandidateGuard(self.sessions_root)
        self._deletion_guard.require()
        session_root = scoped_storage_path(
            self.sessions_root,
            session_id,
            label="session_id",
        )
        self.session_id = session_root.name
        self.root = session_root / "artifacts"
        self.archive_root = (
            self.sessions_root / "archives" / "artifacts" / self.session_id
        )

    def _text_path(self, artifact_id: str) -> Path:
        return self.root / f"{artifact_id}.txt"

    def _metadata_path(self, artifact_id: str) -> Path:
        return self.root / f"{artifact_id}.json"

    def create(self, text: str, *, kind: str) -> TextArtifact:
        self._deletion_guard.require()
        if self.archive_root.exists():
            raise RuntimeError(f"Cannot add an artifact to archived session: {self.session_id}")
        ensure_dir(self.root)
        artifact_id = new_id("artifact")
        text_path = self._text_path(artifact_id)
        metadata_path = self._metadata_path(artifact_id)
        write_text(text_path, text, encoding="utf-8")
        artifact = TextArtifact(
            artifact_id=artifact_id,
            kind=str(kind),
            path=str(text_path),
            metadata_path=str(metadata_path),
            created_at=utc_now_iso(),
            size_chars=len(text),
            sha256=sha256_text(text),
        )
        write_text(metadata_path, json.dumps(asdict(artifact), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return artifact

    def create_from_file(self, source: Path, *, kind: str) -> TextArtifact:
        """Persist exact bytes with bounded memory; text views disclose decoding policy."""
        self._deletion_guard.require()
        if self.archive_root.exists():
            raise RuntimeError(f"Cannot add an artifact to archived session: {self.session_id}")
        ensure_dir(self.root)
        artifact_id = new_id("artifact")
        text_path = self._text_path(artifact_id)
        metadata_path = self._metadata_path(artifact_id)
        temporary = text_path.with_suffix(".pending")
        digest = hashlib.sha256()
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        size_chars = size_bytes = 0
        try:
            with source.open("rb") as incoming, temporary.open("xb") as outgoing:
                while chunk := incoming.read(65536):
                    outgoing.write(chunk)
                    digest.update(chunk)
                    size_bytes += len(chunk)
                    size_chars += len(decoder.decode(chunk))
                size_chars += len(decoder.decode(b"", final=True))
                outgoing.flush()
                os.fsync(outgoing.fileno())
            os.replace(temporary, text_path)
            artifact = TextArtifact(
                artifact_id=artifact_id, kind=str(kind), path=str(text_path),
                metadata_path=str(metadata_path), created_at=utc_now_iso(),
                size_chars=size_chars, sha256=digest.hexdigest(),
                size_bytes=size_bytes, decoding_errors="replace",
            )
            write_text(metadata_path, json.dumps(asdict(artifact), indent=2, sort_keys=True) + "\n", encoding="utf-8")
            return artifact
        except BaseException:
            temporary.unlink(missing_ok=True)
            # Never return a successful artifact reference without its metadata.
            if not metadata_path.exists():
                text_path.unlink(missing_ok=True)
            raise

    @staticmethod
    def _measure(path: Path, *, errors: str) -> tuple[int, int, str]:
        digest = hashlib.sha256()
        decoder = codecs.getincrementaldecoder("utf-8")(errors=errors)
        size_chars = size_bytes = 0
        with path.open("rb") as source:
            while chunk := source.read(65536):
                digest.update(chunk)
                size_bytes += len(chunk)
                size_chars += len(decoder.decode(chunk))
            size_chars += len(decoder.decode(b"", final=True))
        return size_chars, size_bytes, digest.hexdigest()

    def get(self, artifact_id: str) -> TextArtifact:
        self._deletion_guard.require()
        if not artifact_id or "/" in artifact_id or "\\" in artifact_id or ".." in artifact_id:
            raise ValueError("invalid artifact_id")
        archived_metadata_path = self.archive_root / f"{artifact_id}.json"
        if archived_metadata_path.exists():
            metadata_path = archived_metadata_path
            artifact_root = self.archive_root
        else:
            metadata_path = self._metadata_path(artifact_id)
            artifact_root = self.root
        if not metadata_path.exists():
            raise FileNotFoundError(f"Unknown artifact: {artifact_id}")
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        artifact = TextArtifact(**payload)
        expected = (artifact_root / f"{artifact_id}.txt").resolve()
        actual = Path(artifact.path).resolve()
        if (
            actual != expected
            or Path(artifact.metadata_path).resolve() != metadata_path.resolve()
            or not actual.is_file()
        ):
            raise ValueError(f"Invalid artifact metadata for {artifact_id}")
        if artifact.decoding_errors not in {"strict", "replace"}:
            raise ValueError(f"Invalid artifact decoding policy: {artifact_id}")
        chars, size_bytes, digest = self._measure(actual, errors=artifact.decoding_errors)
        if (chars != artifact.size_chars or digest != artifact.sha256
                or artifact.size_bytes is not None and size_bytes != artifact.size_bytes):
            raise ValueError(f"Artifact failed integrity verification: {artifact_id}")
        return artifact

    def read(self, artifact_id: str, *, start_offset: int = 0, max_chars: int = 4000) -> dict[str, object]:
        if start_offset < 0:
            raise ValueError("start_offset must be non-negative")
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        artifact = self.get(artifact_id)
        self._deletion_guard.require()
        start = min(start_offset, artifact.size_chars)
        end = min(artifact.size_chars, start + max_chars)
        # Character offsets remain stable across Unicode and CRLF boundaries.
        with Path(artifact.path).open("r", encoding="utf-8", errors=artifact.decoding_errors, newline="") as source:
            remaining = start
            while remaining:
                skipped = source.read(min(remaining, 65536))
                if not skipped:
                    raise ValueError(f"Artifact changed during read: {artifact_id}")
                remaining -= len(skipped)
            text = source.read(end - start)
        if len(text) != end - start:
            raise ValueError(f"Artifact changed during read: {artifact_id}")
        return {
            "artifact_id": artifact.artifact_id,
            "kind": artifact.kind,
            "start_offset": start,
            "end_offset": end,
            "next_offset": end,
            "finished": end >= artifact.size_chars,
            "total_chars": artifact.size_chars,
            "sha256": artifact.sha256,
            "size_bytes": artifact.size_bytes,
            "decoding_errors": artifact.decoding_errors,
            "text": text,
        }

    @staticmethod
    def _archive_stamp(path: Path, *, directory: bool = False) -> tuple:
        info = path.lstat()
        if path.resolve() != path or (
            not stat.S_ISDIR(info.st_mode) if directory else
            not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
        ):
            raise ValueError("Artifact archive requires direct regular files and directories")
        return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink,
                info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    def _archive_inventory(self, root: Path, *, locator_root: Path | None = None):
        """Read exact pairs without following indirect paths or trusting names.

        The caller must quiesce artifact writers. Stable identity checks
        detect changes during this read, not arbitrary future mutation.
        locator_root is the final path represented in staged metadata.
        """
        self._deletion_guard.require()
        locator_root = root if locator_root is None else locator_root
        before = self._archive_stamp(root, directory=True)
        paths = {p.name: p for p in root.iterdir()}
        stamps = {name: self._archive_stamp(p) for name, p in paths.items()}
        text_ids = {p.stem for p in paths.values() if p.suffix == ".txt"}
        meta_ids = {p.stem for p in paths.values() if p.suffix == ".json"}
        if (text_ids != meta_ids or set(paths) !=
                {f"{i}{suffix}" for i in text_ids for suffix in (".txt", ".json")}):
            raise ValueError("Artifact archive inventory is incomplete or unsupported")
        inventory = {}
        def unique(pairs):
            obj = {}
            for key, value in pairs:
                if key in obj:
                    raise ValueError("Duplicate artifact metadata field")
                obj[key] = value
            return obj
        for artifact_id in sorted(meta_ids):
            metadata = paths[artifact_id + ".json"]
            text = paths[artifact_id + ".txt"]
            # Metadata is a small fixed-schema description, not the
            # artifact payload. Payloads remain streamed without a size cap.
            if metadata.stat().st_size > 1024 * 1024:
                raise ValueError("Artifact metadata exceeds supported size")
            payload = json.loads(metadata.read_text(encoding="utf-8"), object_pairs_hook=unique)
            artifact = TextArtifact(**payload)
            if (artifact.artifact_id != artifact_id
                    or artifact.path != str(locator_root / text.name)
                    or artifact.metadata_path != str(locator_root / metadata.name)
                    or artifact.decoding_errors not in {"strict", "replace"}
                    or type(artifact.size_chars) is not int or artifact.size_chars < 0
                    or (artifact.size_bytes is not None and
                        (type(artifact.size_bytes) is not int or artifact.size_bytes < 0))):
                raise ValueError("Artifact archive metadata identity is unverified")
            chars, size_bytes, digest = self._measure(text, errors=artifact.decoding_errors)
            if (chars != artifact.size_chars or digest != artifact.sha256
                    or (artifact.size_bytes is not None and size_bytes != artifact.size_bytes)):
                raise ValueError("Artifact archive content failed integrity verification")
            # Only the two location fields may differ between the active
            # original and its archive. Include exact measured byte identity
            # even for legacy metadata without size_bytes.
            identity = {k: v for k, v in payload.items() if k not in {"path", "metadata_path"}}
            inventory[artifact_id] = (
                json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False),
                size_bytes, digest,
            )
        if (self._archive_stamp(root, directory=True) != before
                or set(p.name for p in root.iterdir()) != set(paths)
                or any(self._archive_stamp(p) != stamps[name] for name, p in paths.items())):
            raise ValueError("Artifact archive changed during verification")
        return inventory

    @staticmethod
    def _sync_archive_directory(path: Path) -> None:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def verify_archived(self) -> int:
        """Verify available archived pairs; absence is not full backup coverage."""
        self._deletion_guard.require()
        if not os.path.lexists(self.archive_root):
            return 0
        return len(self._archive_inventory(self.archive_root))

    def archive(self) -> int:
        self._deletion_guard.require()
        if not os.path.lexists(self.root):
            return self.verify_archived()
        original = self._archive_inventory(self.root)
        if os.path.lexists(self.archive_root):
            if (self._archive_inventory(self.archive_root) != original
                    or self._archive_inventory(self.root) != original):
                raise ValueError(f"Artifact archive differs from active session: {self.session_id}")
            return len(original)
        if self.archive_root.parent.resolve() != self.archive_root.parent:
            raise ValueError("Artifact archive parent is indirect")
        ensure_dir(self.archive_root.parent)
        self._archive_stamp(self.archive_root.parent, directory=True)
        temporary = self.archive_root.with_name(self.archive_root.name + ".tmp")
        # A previous interrupted staging directory is evidence. Never
        # delete an unknown previous attempt to make a retry look clean.
        if os.path.lexists(temporary):
            raise ValueError("Unreconciled artifact archive staging directory")
        temporary.mkdir(mode=0o700, exist_ok=False)
        # Exclusive output files; an interrupted attempt remains available
        # for independent reconciliation. The original is never removed here.
        for artifact_id in original:
            source = self.root / (artifact_id + ".txt")
            target = temporary / source.name
            with source.open("rb") as incoming, target.open("xb") as outgoing:
                shutil.copyfileobj(incoming, outgoing, length=65536)
                outgoing.flush()
                os.fsync(outgoing.fileno())
            metadata = self.root / (artifact_id + ".json")
            payload = json.loads(metadata.read_text(encoding="utf-8"))
            payload["path"] = str(self.archive_root / source.name)
            payload["metadata_path"] = str(self.archive_root / metadata.name)
            with (temporary / metadata.name).open("x", encoding="utf-8") as outgoing:
                outgoing.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
                outgoing.flush()
                os.fsync(outgoing.fileno())
        if (self._archive_inventory(temporary, locator_root=self.archive_root) != original
                or self._archive_inventory(self.root) != original):
            raise ValueError("Artifact archive staging differs from active original")
        for path in temporary.iterdir():
            path.chmod(0o444)
        temporary.chmod(0o755)
        self._sync_archive_directory(temporary)
        if os.path.lexists(self.archive_root):
            raise ValueError("Artifact archive appeared during staging")
        os.rename(temporary, self.archive_root)
        self._sync_archive_directory(self.archive_root.parent)
        self._sync_archive_directory(self.archive_root.parent.parent)
        if (self._archive_inventory(self.archive_root) != original
                or self._archive_inventory(self.root) != original):
            raise ValueError("Artifact archive readback differs from active original")
        return len(original)
