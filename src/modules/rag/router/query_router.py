import logging
from pathlib import Path
import re
from core.settings import settings
from openai import AsyncOpenAI
from clients.openai_client import model_client

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_PUNCT_STRIP_RE = re.compile(r"^[\s!?.:;,'\"-]+|[\s!?.:;,'\"-]+$")
_WHITESPACE_RE = re.compile(r"\s+")

def load_greetings(path: Path) -> set[str]:
    if not path.exists():
        logger.warning("Greetings file not found at %s; fast-path disabled.", path)
        return set()
    with open(path, encoding="utf-8") as f:
        return {line.strip().lower() for line in f if line.strip()}


GREETINGS_SET: set[str] = load_greetings(_PROJECT_ROOT / "public" / "greetings.txt")


class QueryRouter:
    def __init__(
        self,
        model_name: str = settings.MAIN_LLM_MODEL_NAME,
        client: AsyncOpenAI | None = model_client
    ):
        self.client = client if client else (
            AsyncOpenAI(
                base_url=settings.LLM_PROVIDER_URL,
                api_key=(
                    settings.LLM_API_KEY.get_secret_value()
                    if settings.LLM_API_KEY else "no-api-key"
                )
            )
        )
    
    def _normalize_text(self, text: str) -> str:
        stripped = _PUNCT_STRIP_RE.sub("", text.strip().lower())
        return _WHITESPACE_RE.sub(" ", stripped)
