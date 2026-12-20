from quickserve.core.config import Settings


def test_secrets_have_no_defaults():
    s = Settings(_env_file=None)
    assert s.openrouter_api_key is None
    assert s.deepgram_api_key is None and s.hf_token is None
    assert s.razorpay_key_secret is None and s.stripe_secret_key is None


def test_secrets_are_masked_in_repr(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-super-secret")
    s = Settings(_env_file=None)
    assert "sk-or-super-secret" not in repr(s)
    assert s.openrouter_api_key.get_secret_value() == "sk-or-super-secret"


def test_cors_origins_parsing(monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", " https://a.example , https://b.example/ ,,")
    assert Settings(_env_file=None).cors_origins_list == ["https://a.example", "https://b.example"]


def test_legacy_unused_env_names_do_not_change_llm_behaviour(monkeypatch):
    # The legacy .env sets these, but the legacy code ignored them. If we honoured
    # them, copying the old .env would swap the model and truncate JSON replies.
    monkeypatch.setenv("OPENROUTER_MODEL", "some/other:free")
    monkeypatch.setenv("OPENROUTER_MAX_TOKENS", "100")
    s = Settings(_env_file=None)
    # (which model is the default changes as free models are retired; the point is that
    # the legacy variable names do not override it)
    assert s.llm_model == Settings.model_fields["llm_model"].default != "some/other:free"
    assert s.llm_max_tokens == 1024            # not the ignored legacy value of 100


def test_llm_defaults_have_fallbacks_and_reasoning_budget():
    s = Settings(_env_file=None)
    fallbacks = s.llm_fallback_models_list
    assert fallbacks and all(":" in m or "/" in m for m in fallbacks)   # a parsed, non-empty list
    assert s.llm_model not in fallbacks
    assert s.llm_reasoning_effort == "low"


def test_llm_settings_are_overridable(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "x/y:free")
    monkeypatch.setenv("LLM_MAX_TOKENS", "256")
    s = Settings(_env_file=None)
    assert s.llm_model == "x/y:free" and s.llm_max_tokens == 256


def test_payment_flags_parse(monkeypatch):
    monkeypatch.setenv("PAYMENT_MOCK_USE_UPI", "true")
    assert Settings(_env_file=None).payment_mock_use_upi is True
