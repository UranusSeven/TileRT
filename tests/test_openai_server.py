from tilert.openai_server import (
    OpenAIError,
    ServerConfig,
    TileRTService,
    apply_chat_template,
    completion_prompt_to_text,
    content_to_text,
    create_app,
    messages_to_prompt,
    request_sampling,
    tokenize_prompt,
    truncate_on_stop,
)


class FakeTokenizer:
    def __init__(self):
        self.messages = None

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, **kwargs):
        self.messages = messages
        assert tokenize is True
        assert add_generation_prompt is True
        assert kwargs["enable_thinking"] is False
        return [10, 20, 30]

    def encode(self, text, add_special_tokens=False):
        return text.split()


class FakeGenerator:
    def __init__(self):
        self.tokenizer = FakeTokenizer()
        self.max_new_tokens = 0
        self.sampling_seed = 0
        self.updated = None
        self.calls = []
        self.cleaned = False

    def update_sampling_params(self, **kwargs):
        self.updated = kwargs

    def generate(self, prompt, print_log=True, with_mtp=None, prompt_tokens=None):
        self.calls.append(
            {
                "prompt": prompt,
                "print_log": print_log,
                "with_mtp": with_mtp,
                "prompt_tokens": prompt_tokens,
            }
        )
        prompt_len = len(prompt_tokens) if prompt_tokens is not None else 4
        return "hello stop world", [0.1], [], prompt_len

    def cleanup(self):
        self.cleaned = True


def test_content_to_text_supports_openai_text_parts():
    assert content_to_text("hello") == "hello"
    assert (
        content_to_text([{"type": "text", "text": "hel"}, {"type": "text", "text": "lo"}])
        == "hello"
    )


def test_messages_to_prompt_adds_assistant_suffix():
    prompt = messages_to_prompt(
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
        ]
    )
    assert prompt == "system: Be brief.\nuser: Hi\nassistant:"


def test_apply_chat_template_normalizes_message_content():
    tokenizer = FakeTokenizer()
    tokens = apply_chat_template(
        tokenizer,
        [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
        enable_thinking=False,
    )
    assert tokens == [10, 20, 30]
    assert tokenizer.messages == [{"role": "user", "content": "Hi"}]


def test_completion_prompt_rejects_batches_and_token_ids():
    assert completion_prompt_to_text(["only one"]) == "only one"
    try:
        completion_prompt_to_text(["one", "two"])
    except OpenAIError as exc:
        assert "batch prompts" in str(exc)
    else:
        raise AssertionError("expected batch prompt rejection")

    try:
        completion_prompt_to_text([[1, 2, 3]])
    except OpenAIError as exc:
        assert "token-id prompts" in str(exc)
    else:
        raise AssertionError("expected token-id prompt rejection")


def test_tokenize_prompt_uses_raw_prompt_tokens():
    assert tokenize_prompt(FakeTokenizer(), "hello world") == ["hello", "world"]


def test_request_sampling_supports_openai_and_tilert_knobs():
    sampling = request_sampling(
        {"temperature": 0.7, "top_p": 0.9, "top_k": 32, "seed": 123, "with_mtp": True},
        ServerConfig(),
    )
    assert sampling == {
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 32,
        "seed": 123,
        "use_topp": True,
        "with_mtp": True,
    }


def test_truncate_on_stop_uses_earliest_marker():
    assert truncate_on_stop("abc def ghi", ["ghi", "def"]) == "abc "


def test_chat_completion_endpoint_shape():
    config = ServerConfig(model="glm5", max_new_tokens=8)
    service = TileRTService(FakeGenerator(), config)
    app = create_app(config, service=service)

    from fastapi.testclient import TestClient

    client = TestClient(app)
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "glm5",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 5,
            "temperature": 0.5,
            "top_p": 1.0,
            "stop": " stop",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["object"] == "chat.completion"
    assert payload["choices"][0]["message"] == {"role": "assistant", "content": "hello"}
    assert payload["usage"] == {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}
    assert service.generator.calls[0]["prompt_tokens"] == [10, 20, 30]
    assert service.generator.updated == {
        "temperature": 0.5,
        "top_p": 1.0,
        "top_k": 256,
        "use_topp": False,
    }


def test_streaming_is_explicitly_rejected():
    config = ServerConfig(model="glm5")
    service = TileRTService(FakeGenerator(), config)
    app = create_app(config, service=service)

    from fastapi.testclient import TestClient

    client = TestClient(app)
    response = client.post(
        "/v1/completions",
        json={"model": "glm5", "prompt": "Hi", "stream": True},
    )

    assert response.status_code == 501
    assert "streaming" in response.json()["error"]["message"]


def test_completion_endpoint_uses_raw_prompt_tokens():
    config = ServerConfig(model="glm5", max_new_tokens=8)
    service = TileRTService(FakeGenerator(), config)
    app = create_app(config, service=service)

    from fastapi.testclient import TestClient

    client = TestClient(app)
    response = client.post(
        "/v1/completions",
        json={"model": "glm5", "prompt": "hello world", "max_tokens": 5},
    )

    assert response.status_code == 200
    assert service.generator.calls[0]["prompt_tokens"] == ["hello", "world"]
