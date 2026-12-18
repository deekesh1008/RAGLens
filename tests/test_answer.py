from app.core.config import Settings
from app.rag.answer import GroqUnavailableError, generate_answer


class MissingKeySettings(Settings):
    groq_api_key: str = ""


def test_missing_groq_key_is_reported():
    settings = Settings(groq_api_key="")
    try:
        generate_answer(settings, "test question", [])
    except RuntimeError as exc:
        assert "GROQ_API_KEY" in str(exc)
    else:
        raise AssertionError("Missing Groq key did not raise an error")
