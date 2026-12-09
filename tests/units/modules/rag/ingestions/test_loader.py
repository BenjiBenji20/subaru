import hashlib
from pathlib import Path
from typing import get_args, get_origin, get_type_hints

import httpx
import pytest
from pydantic import ValidationError

from modules.rag.ingestions.loader import FileLoader, LoadedFile, LoadedFileSession


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class FakeHttpxStream:
    """Class-based context manager mimicking ``httpx.stream`` for offline unit tests."""

    def __init__(
        self,
        chunks: list[bytes] | None = None,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
        enter_error: Exception | None = None,
        stream_error_after: int | None = None,
        stream_error: Exception | None = None,
    ):
        self.chunks = chunks if chunks is not None else []
        self.status_code = status_code
        self.headers_dict = headers or {}
        self.enter_error = enter_error
        self.stream_error_after = stream_error_after
        self.stream_error = stream_error
        self.recorded_calls: list[dict] = []
        self._response: httpx.Response | None = None

    def __call__(self, method: str, url: str, **kwargs) -> "FakeHttpxStream":
        self.recorded_calls.append({"method": method, "url": url, "kwargs": kwargs})
        request = httpx.Request(method, url)
        self._response = httpx.Response(
            status_code=self.status_code,
            headers=self.headers_dict,
            request=request,
        )
        return self

    def __enter__(self) -> "FakeHttpxStream":
        if self.enter_error is not None:
            raise self.enter_error
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        return None

    @property
    def headers(self) -> httpx.Headers:
        assert self._response is not None
        return self._response.headers

    def raise_for_status(self) -> None:
        assert self._response is not None
        self._response.raise_for_status()

    def iter_bytes(self, chunk_size: int = 65536):
        for idx, chunk in enumerate(self.chunks):
            if self.stream_error_after is not None and idx == self.stream_error_after:
                assert self.stream_error is not None
                raise self.stream_error
            yield chunk


# ---------------------------------------------------------------------------
# LoadedFile Schema & FileLoader Initialization
# ---------------------------------------------------------------------------


def test_loaded_file_schema_defaults_and_validation(tmp_path: Path):
    lf = LoadedFile(
        local_path=tmp_path / "doc.pdf",
        source="doc.pdf",
        content_hash="abc123",
    )
    assert lf.local_path == tmp_path / "doc.pdf"
    assert lf.source == "doc.pdf"
    assert lf.content_hash == "abc123"
    assert lf.is_temp is False

    with pytest.raises(ValidationError):
        LoadedFile(local_path=tmp_path / "doc.pdf", source="doc.pdf")  # type: ignore[call-arg]


def test_file_loader_init_defaults_and_normalization(tmp_path: Path):
    default_loader = FileLoader()
    assert default_loader.timeout == 30.0
    assert default_loader.temp_dir is None
    assert default_loader.allowed_extensions is None

    custom_loader = FileLoader(
        timeout=12.5,
        temp_dir=str(tmp_path / "downloads"),
        allowed_extensions={".PDF", ".Md", ".TXT"},
    )
    assert custom_loader.timeout == 12.5
    assert isinstance(custom_loader.temp_dir, Path)
    assert custom_loader.temp_dir == tmp_path / "downloads"
    assert custom_loader.allowed_extensions == {".pdf", ".md", ".txt"}


def test_loader_return_type_annotations():
    assert get_type_hints(FileLoader.load)["return"] is LoadedFileSession
    load_files_ret = get_type_hints(FileLoader.load_files)["return"]
    assert get_origin(load_files_ret) is list
    assert get_args(load_files_ret) == (LoadedFile,)
    assert get_type_hints(FileLoader._is_url)["return"] is bool
    assert get_type_hints(FileLoader._resolve_suffix)["return"] is str
    assert get_type_hints(FileLoader._hash_file)["return"] is str


# ---------------------------------------------------------------------------
# URL Detection & Suffix Resolution Edge Cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("http://example.com/file.pdf", True),
        ("https://example.com/file.pdf", True),
        ("https://bucket.s3.amazonaws.com/a/b/c.md?sig=123", True),
        ("HTTP://EXAMPLE.COM/file.pdf", False),
        ("ftp://example.com/file.pdf", False),
        ("file:///tmp/file.pdf", False),
        ("/local/path/file.pdf", False),
        ("C:\\Users\\docs\\file.pdf", False),
        ("", False),
        (Path("https://example.com/file.pdf"), False),
    ],
)
def test_is_url_edge_cases(target: str | Path, expected: bool):
    loader = FileLoader()
    assert loader._is_url(target) is expected


@pytest.mark.parametrize(
    ("url", "content_type", "expected"),
    [
        ("https://example.com/docs/report.pdf", None, ".pdf"),
        ("https://example.com/docs/report.pdf?token=abc#page=2", None, ".pdf"),
        ("https://example.com/docs/notes.md", "text/plain", ".md"),
        ("https://example.com/docs/archive.tar.gz", "application/pdf", ".gz"),
        ("https://example.com/download/123", "application/pdf", ".pdf"),
        ("https://example.com/download/123", "application/pdf; charset=binary", ".pdf"),
        ("https://example.com/download/123", "  TEXT/MARKDOWN ; charset=utf-8 ", ".md"),
        ("https://example.com/download/123", "text/plain; charset=utf-8", ".txt"),
        ("https://example.com/download/123", "application/octet-stream", ""),
        ("https://example.com/download/123", "", ""),
        ("https://example.com/download/123", None, ""),
    ],
)
def test_resolve_suffix_edge_cases(url: str, content_type: str | None, expected: str):
    loader = FileLoader()
    assert loader._resolve_suffix(url, content_type) == expected


# ---------------------------------------------------------------------------
# File Hashing
# ---------------------------------------------------------------------------


def test_hash_file_empty_small_and_multichunk(tmp_path: Path):
    loader = FileLoader()

    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    assert loader._hash_file(empty) == hashlib.sha256(b"").hexdigest()

    small = tmp_path / "small.txt"
    small_bytes = b"hello world"
    small.write_bytes(small_bytes)
    assert loader._hash_file(small) == hashlib.sha256(small_bytes).hexdigest()

    # > 65536 bytes to exercise multiple read iterations
    large = tmp_path / "large.bin"
    large_bytes = b"0123456789abcdef" * 10_000  # 160,000 bytes
    large.write_bytes(large_bytes)
    assert loader._hash_file(large) == hashlib.sha256(large_bytes).hexdigest()


def test_hash_file_missing_raises_file_not_found(tmp_path: Path):
    loader = FileLoader()
    with pytest.raises(FileNotFoundError):
        loader._hash_file(tmp_path / "missing.txt")


# ---------------------------------------------------------------------------
# Local File & Directory Loading (Happy Paths & Edge Cases)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("as_str", [False, True])
def test_load_local_file_path_and_str(tmp_path: Path, as_str: bool):
    f = tmp_path / "sample.md"
    payload = b"# Title\n\nContent\n"
    f.write_bytes(payload)

    loader = FileLoader()
    target: str | Path = str(f) if as_str else f
    result = loader.load_files(target)

    assert len(result) == 1
    loaded = result[0]
    assert loaded.local_path == f
    assert loaded.source == str(f)
    assert loaded.content_hash == hashlib.sha256(payload).hexdigest()
    assert loaded.is_temp is False


def test_load_directory_recursive_sorted_and_skips_subdirs(tmp_path: Path):
    root = tmp_path / "docs"
    nested = root / "b_sub" / "deep"
    empty_sub = root / "c_empty"
    nested.mkdir(parents=True)
    empty_sub.mkdir(parents=True)

    f_a = root / "a.txt"
    f_b = nested / "b.md"
    f_z = root / "z.py"
    f_a.write_text("alpha", encoding="utf-8")
    f_b.write_text("beta", encoding="utf-8")
    f_z.write_text("gamma = 1", encoding="utf-8")

    loader = FileLoader()
    loaded = loader.load_files(root)

    expected_order = sorted([f_a, f_b, f_z])
    assert [item.local_path for item in loaded] == expected_order
    assert all(item.is_temp is False for item in loaded)
    assert [item.content_hash for item in loaded] == [
        hashlib.sha256(p.read_bytes()).hexdigest() for p in expected_order
    ]


def test_load_directory_respects_allowed_extensions_case_insensitively(tmp_path: Path):
    root = tmp_path / "filtered"
    root.mkdir()
    keep_md = root / "guide.md"
    keep_upper = root / "REPORT.PDF"
    skip_txt = root / "notes.txt"
    skip_no_ext = root / "Makefile"

    for p in (keep_md, keep_upper, skip_txt, skip_no_ext):
        p.write_text("content", encoding="utf-8")

    loader = FileLoader(allowed_extensions={".MD", ".pdf"})
    loaded = loader.load_files(root)

    assert [item.local_path for item in loaded] == sorted([keep_md, keep_upper])


def test_load_directory_empty_and_empty_allowed_extensions(tmp_path: Path):
    empty_dir = tmp_path / "empty_dir"
    (empty_dir / "nested_empty").mkdir(parents=True)
    assert FileLoader().load_files(empty_dir) == []

    populated = tmp_path / "populated"
    populated.mkdir()
    (populated / "doc.md").write_text("hi", encoding="utf-8")
    assert FileLoader(allowed_extensions=set()).load_files(populated) == []


def test_load_files_nonexistent_local_path_raises_file_not_found(tmp_path: Path):
    loader = FileLoader()
    missing = tmp_path / "does_not_exist.pdf"
    with pytest.raises(FileNotFoundError, match="Path not found"):
        loader.load_files(missing)


# ---------------------------------------------------------------------------
# URL Download (Happy Paths, Edge Cases, Sad Paths)
# ---------------------------------------------------------------------------


def test_download_url_streams_chunks_hashes_and_creates_temp_dir(
    tmp_path: Path, monkeypatch
):
    temp_dir = tmp_path / "nested_tmp" / "downloads"
    assert not temp_dir.exists()

    stream = FakeHttpxStream(
        chunks=[b"first part ", b"", b"second part"],
        headers={"content-type": "text/markdown"},
    )
    monkeypatch.setattr("modules.rag.ingestions.loader.httpx.stream", stream)

    loader = FileLoader(timeout=15.0, temp_dir=temp_dir)
    url = "https://example.com/files/doc.md?token=abc"
    loaded_list = loader.load_files(url)

    assert len(loaded_list) == 1
    loaded = loaded_list[0]
    try:
        assert temp_dir.exists()
        assert loaded.local_path.parent == temp_dir
        assert loaded.local_path.suffix == ".md"
        assert loaded.local_path.read_bytes() == b"first part second part"
        assert loaded.source == url
        assert loaded.content_hash == hashlib.sha256(b"first part second part").hexdigest()
        assert loaded.is_temp is True

        assert len(stream.recorded_calls) == 1
        call = stream.recorded_calls[0]
        assert call["method"] == "GET"
        assert call["url"] == url
        assert call["kwargs"] == {"follow_redirects": True, "timeout": 15.0}
    finally:
        loader.cleanup(loaded_list)


def test_download_url_uses_content_type_suffix_when_url_has_no_extension(
    tmp_path: Path, monkeypatch
):
    stream = FakeHttpxStream(
        chunks=[b"%PDF-1.4\nbody"],
        headers={"content-type": "application/pdf; charset=binary"},
    )
    monkeypatch.setattr("modules.rag.ingestions.loader.httpx.stream", stream)

    loader = FileLoader(temp_dir=tmp_path)
    loaded_list = loader.load_files("https://cdn.example.com/objects/998877")
    try:
        assert loaded_list[0].local_path.suffix == ".pdf"
        assert loaded_list[0].is_temp is True
    finally:
        loader.cleanup(loaded_list)


def test_download_url_empty_body_succeeds_with_empty_sha256(
    tmp_path: Path, monkeypatch
):
    stream = FakeHttpxStream(chunks=[], headers={"content-type": "text/plain"})
    monkeypatch.setattr("modules.rag.ingestions.loader.httpx.stream", stream)

    loader = FileLoader(temp_dir=tmp_path)
    loaded_list = loader.load_files("https://example.com/empty.txt")
    try:
        loaded = loaded_list[0]
        assert loaded.local_path.read_bytes() == b""
        assert loaded.content_hash == hashlib.sha256(b"").hexdigest()
    finally:
        loader.cleanup(loaded_list)


@pytest.mark.parametrize("status_code", [400, 403, 404, 500, 503])
def test_download_url_http_error_raises_and_leaves_no_temp_file(
    tmp_path: Path, monkeypatch, status_code: int
):
    temp_dir = tmp_path / f"http_{status_code}"
    temp_dir.mkdir()
    stream = FakeHttpxStream(chunks=[b"err"], status_code=status_code)
    monkeypatch.setattr("modules.rag.ingestions.loader.httpx.stream", stream)

    loader = FileLoader(temp_dir=temp_dir)
    with pytest.raises(httpx.HTTPStatusError):
        loader.load_files("https://example.com/fail.pdf")

    assert list(temp_dir.iterdir()) == []


def test_download_url_mid_stream_failure_cleans_up_partial_temp_file(
    tmp_path: Path, monkeypatch
):
    temp_dir = tmp_path / "partial_fail"
    temp_dir.mkdir()
    stream = FakeHttpxStream(
        chunks=[b"partial bytes written before crash", b"never reached"],
        stream_error_after=1,
        stream_error=httpx.ReadError("connection reset mid-stream"),
    )
    monkeypatch.setattr("modules.rag.ingestions.loader.httpx.stream", stream)

    loader = FileLoader(temp_dir=temp_dir)
    with pytest.raises(httpx.ReadError, match="connection reset"):
        loader.load_files("https://example.com/stream.pdf")

    # Partially written temp file must be unlinked by except block
    assert list(temp_dir.iterdir()) == []


@pytest.mark.parametrize(
    "exc",
    [
        httpx.ConnectError("DNS lookup failed"),
        httpx.TimeoutException("request timed out"),
    ],
)
def test_download_url_network_error_before_temp_creation_propagates_cleanly(
    tmp_path: Path, monkeypatch, exc: Exception
):
    temp_dir = tmp_path / "net_err"
    temp_dir.mkdir()
    stream = FakeHttpxStream(enter_error=exc)
    monkeypatch.setattr("modules.rag.ingestions.loader.httpx.stream", stream)

    loader = FileLoader(temp_dir=temp_dir)
    with pytest.raises(type(exc)):
        loader.load_files("https://example.com/unreachable.pdf")

    assert list(temp_dir.iterdir()) == []


# ---------------------------------------------------------------------------
# Cleanup & LoadedFileSession Context Manager
# ---------------------------------------------------------------------------


def test_cleanup_deletes_only_temp_files_and_tolerates_missing(tmp_path: Path):
    local_file = tmp_path / "keep_me.txt"
    temp_file = tmp_path / "delete_me.txt"
    already_gone = tmp_path / "already_gone.txt"
    local_file.write_text("keep", encoding="utf-8")
    temp_file.write_text("temp", encoding="utf-8")

    files = [
        LoadedFile(local_path=local_file, source=str(local_file), content_hash="h1", is_temp=False),
        LoadedFile(local_path=temp_file, source="https://example.com/a.txt", content_hash="h2", is_temp=True),
        LoadedFile(local_path=already_gone, source="https://example.com/b.txt", content_hash="h3", is_temp=True),
    ]

    FileLoader().cleanup(files)

    assert local_file.exists()
    assert not temp_file.exists()


def test_load_session_preserves_local_file_on_exit(tmp_path: Path):
    f = tmp_path / "local.txt"
    f.write_text("local body", encoding="utf-8")

    loader = FileLoader()
    session = loader.load(f)
    assert isinstance(session, LoadedFileSession)

    with session as loaded_files:
        assert len(loaded_files) == 1
        assert loaded_files[0].local_path == f
        assert loaded_files[0].is_temp is False

    assert f.exists()


def test_load_session_cleans_up_url_temp_file_on_normal_exit_and_exception(
    tmp_path: Path, monkeypatch
):
    temp_dir = tmp_path / "session_tmp"
    monkeypatch.setattr(
        "modules.rag.ingestions.loader.httpx.stream",
        FakeHttpxStream(chunks=[b"remote payload"], headers={"content-type": "text/plain"}),
    )
    loader = FileLoader(temp_dir=temp_dir)

    # Normal exit
    downloaded_path: Path | None = None
    with loader.load("https://example.com/a.txt") as files:
        assert len(files) == 1
        downloaded_path = files[0].local_path
        assert downloaded_path.exists()
    assert downloaded_path is not None
    assert not downloaded_path.exists()
    assert list(temp_dir.iterdir()) == []

    # Exception raised inside with-block must propagate AND still clean up temp file
    monkeypatch.setattr(
        "modules.rag.ingestions.loader.httpx.stream",
        FakeHttpxStream(chunks=[b"remote payload 2"], headers={"content-type": "text/plain"}),
    )
    downloaded_path_2: Path | None = None
    with pytest.raises(RuntimeError, match="downstream chunker failed"):
        with loader.load("https://example.com/b.txt") as files:
            downloaded_path_2 = files[0].local_path
            assert downloaded_path_2.exists()
            raise RuntimeError("downstream chunker failed")

    assert downloaded_path_2 is not None
    assert not downloaded_path_2.exists()
    assert list(temp_dir.iterdir()) == []


def test_load_session_raises_file_not_found_on_missing_local_target(tmp_path: Path):
    loader = FileLoader()
    with pytest.raises(FileNotFoundError, match="Path not found"):
        with loader.load(tmp_path / "ghost.md"):
            pass
