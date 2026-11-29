import pytest


@pytest.fixture(autouse=True)
def isolate_llm_configuration(monkeypatch):
    from backend import llm_client

    monkeypatch.setattr(llm_client, "_DOTENV_LOADED", True)
    for key in llm_client._ENV_KEYS:
        monkeypatch.setenv(key, "")
