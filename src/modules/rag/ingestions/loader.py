import hashlib
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel

_CONTENT_TYPE_SUFFIX = {
    "application/pdf": ".pdf",
    "text/markdown": ".md",
    "text/x-markdown": ".md",
    "text/plain": ".txt",
    "text/csv": ".csv",
    "application/csv": ".csv",
    "text/tab-separated-values": ".tsv",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "application/vnd.ms-excel.sheet.macroenabled.12": ".xlsm",
    "application/json": ".json",
    "application/yaml": ".yaml",
    "text/yaml": ".yaml",
    "text/x-yaml": ".yaml",
    "application/x-yaml": ".yaml",
    "application/toml": ".toml",
    "application/xml": ".xml",
    "text/xml": ".xml",
    "text/html": ".html",
    "text/css": ".css",
    "text/javascript": ".js",
    "application/javascript": ".js",
    "text/typescript": ".ts",
    "application/typescript": ".ts",
    "text/x-python": ".py",
    "application/x-python-code": ".py",
    "application/sql": ".sql",
    "text/x-sql": ".sql",
    "application/x-sh": ".sh",
    "text/x-shellscript": ".sh",
}


class LoadedFile(BaseModel):
    """Normalized file descriptor passed from loader to triage and chunker factory."""
    local_path: Path
    source: str
    content_hash: str
    is_temp: bool = False


class LoadedFileSession:
    """Context manager that loads files on enter and cleans up temp downloads on exit."""

    def __init__(self, loader: "FileLoader", target: str | Path):
        self.loader = loader
        self.target = target
        self.files: list[LoadedFile] = []

    def __enter__(self) -> list[LoadedFile]:
        self.files = self.loader.load_files(self.target)
        return self.files

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.loader.cleanup(self.files)


class FileLoader:
    """Load a URL, local file, or local directory into ``list[LoadedFile]``."""
    def __init__(
        self,
        timeout: float = 30.0,
        temp_dir: Path | str | None = None,
        allowed_extensions: set[str] | None = None,
    ):
        self.timeout = timeout
        self.temp_dir = Path(temp_dir) if temp_dir is not None else None
        self.allowed_extensions = (
            {ext.lower() for ext in allowed_extensions}
            if allowed_extensions is not None
            else None
        )

    def load(self, target: str | Path) -> LoadedFileSession:
        """Return a context manager that loads files and cleans up temp downloads on exit."""
        return LoadedFileSession(self, target)

    def load_files(self, target: str | Path) -> list[LoadedFile]:
        """Load target (URL, local file, or directory) into ``list[LoadedFile]``."""
        if self._is_url(target):
            return [self._download_url(str(target))]

        path = Path(target)
        if not path.exists():
            raise FileNotFoundError(f"Path not found: {target}")
        if path.is_dir():
            return self._load_directory(path)
        return [self._load_local_file(path)]

    def cleanup(self, files: list[LoadedFile]) -> None:
        """Delete only temporary downloaded files."""
        for loaded in files:
            if loaded.is_temp:
                loaded.local_path.unlink(missing_ok=True)

    def _is_url(self, target: str | Path) -> bool:
        return isinstance(target, str) and target.startswith(("http://", "https://"))

    def _download_url(self, url: str) -> LoadedFile:
        hasher = hashlib.sha256()
        temp_path: Path | None = None

        try:
            with httpx.stream(
                "GET",
                url,
                follow_redirects=True,
                timeout=self.timeout,
            ) as response:
                response.raise_for_status()
                suffix = self._resolve_suffix(url, response.headers.get("content-type"))

                if self.temp_dir is not None:
                    self.temp_dir.mkdir(parents=True, exist_ok=True)

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix,
                    dir=self.temp_dir,
                ) as tmp:
                    temp_path = Path(tmp.name)
                    for chunk in response.iter_bytes(chunk_size=65536):
                        if chunk:
                            tmp.write(chunk)
                            hasher.update(chunk)
        except Exception:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
            raise

        return LoadedFile(
            local_path=temp_path,
            source=url,
            content_hash=hasher.hexdigest(),
            is_temp=True,
        )

    def _resolve_suffix(self, url: str, content_type: str | None) -> str:
        url_suffix = Path(urlparse(url).path).suffix
        if url_suffix:
            return url_suffix
        if content_type:
            mime = content_type.split(";", 1)[0].strip().lower()
            return _CONTENT_TYPE_SUFFIX.get(mime, "")
        return ""

    def _load_local_file(self, path: Path) -> LoadedFile:
        return LoadedFile(
            local_path=path,
            source=str(path),
            content_hash=self._hash_file(path),
            is_temp=False,
        )

    def _load_directory(self, directory: Path) -> list[LoadedFile]:
        files = sorted(p for p in directory.rglob("*") if p.is_file())
        if self.allowed_extensions is not None:
            files = [p for p in files if p.suffix.lower() in self.allowed_extensions]
        return [self._load_local_file(p) for p in files]

    def _hash_file(self, path: Path) -> str:
        hasher = hashlib.sha256()
        with path.open("rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        return hasher.hexdigest()
