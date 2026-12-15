from pathlib import Path

import pytest

from core.settings import settings
import modules.router.personal_chat.query_router as qr_mod


def test_project_root_resolves_repo_root_and_loads_greetings_wordlist() -> None:
    expected_root = Path(__file__).resolve().parents[5]
    assert qr_mod._PROJECT_ROOT == expected_root
    greetings_file = qr_mod._PROJECT_ROOT / "public" / "greetings.txt"
    assert greetings_file.exists()
    assert len(qr_mod.GREETINGS_SET) > 100
    assert {"hi", "hello", "good morning"}.issubset(qr_mod.GREETINGS_SET)


def test_get_greetings_path_respects_settings_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    custom = tmp_path / "custom_greetings.txt"
    custom.write_text("ahoy\nyo-ho\n", encoding="utf-8")
    monkeypatch.setattr(settings, "GREETINGS_FILE_PATH", str(custom))

    resolved = qr_mod.get_greetings_path()
    assert resolved == custom
    assert qr_mod.load_greetings(resolved) == {"ahoy", "yo-ho"}
