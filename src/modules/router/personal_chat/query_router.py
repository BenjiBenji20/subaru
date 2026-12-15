from loguru import logger
from pathlib import Path
import re
from core.settings import settings
from openai import AsyncOpenAI
from clients.openai_client import get_llm_client

_PROJECT_ROOT = next(
    (
        parent
        for parent in Path(__file__).resolve().parents
        if (parent / "public" / "greetings.txt").exists()
        or (parent / "pyproject.toml").exists()
    ),
    Path(__file__).resolve().parents[4],
)
_PUNCT_STRIP_RE = re.compile(r"^[\s!?.:;,'\"-]+|[\s!?.:;,'\"-]+$")
_WHITESPACE_RE = re.compile(r"\s+")


def get_greetings_path() -> Path:
    """Resolve the greetings wordlist path (GREETINGS_FILE_PATH override or repo/public/greetings.txt)."""
    if settings.GREETINGS_FILE_PATH:
        return Path(settings.GREETINGS_FILE_PATH)
    return _PROJECT_ROOT / "public" / "greetings.txt"


def load_greetings(path: Path) -> set[str]:
    if not path.exists():
        logger.warning("Greetings file not found at %s; fast-path disabled.", path)
        return set()
    with open(path, encoding="utf-8") as f:
        return {line.strip().lower() for line in f if line.strip()}


GREETINGS_SET: set[str] = load_greetings(get_greetings_path())


class QueryRouter:
    def __init__(
        self,
        model_name: str | None = None,
        client: AsyncOpenAI | None = None,
    ):
        self.model_name = model_name or settings.MAIN_LLM_MODEL_NAME
        self.client = client if client is not None else get_llm_client()
    
    def _normalize_text(self, text: str) -> str:
        stripped = _PUNCT_STRIP_RE.sub("", text.strip().lower())
        return _WHITESPACE_RE.sub(" ", stripped)
