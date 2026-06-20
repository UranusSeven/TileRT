"""OpenAI-compatible HTTP API server for TileRT generation."""

from __future__ import annotations

import argparse
import time
import uuid
from dataclasses import dataclass
from threading import Lock
from typing import Any


DEFAULT_MODEL = "deepseek_v3_2"
SUPPORTED_MODELS = ("deepseek_v3_2", "glm5")


@dataclass
class ServerConfig:
    model: str = DEFAULT_MODEL
    model_weights_dir: str | None = None
    max_new_tokens: int = 1024
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 256
    with_mtp: bool = False
    enable_thinking: bool = False
    sampling_seed: int = 42
    use_random_weights: bool = False


class OpenAIError(ValueError):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


def content_to_text(content: Any) -> str:
    """Normalize OpenAI-style message content into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                item_type = item.get("type")
                if item_type in (None, "text", "input_text"):
                    parts.append(str(item.get("text", "")))
        return "".join(parts)
    return str(content)


def messages_to_prompt(messages: list[dict[str, Any]]) -> str:
    """Fallback chat rendering when the tokenizer has no chat template."""
    if not messages:
        raise OpenAIError("'messages' must contain at least one message")

    lines = []
    for message in messages:
        role = str(message.get("role", "user"))
        content = content_to_text(message.get("content"))
        lines.append(f"{role}: {content}")
    lines.append("assistant:")
    return "\n".join(lines)


def apply_chat_template(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    enable_thinking: bool,
) -> list[int] | None:
    """Tokenize chat messages with model-native templates when available."""
    if not hasattr(tokenizer, "apply_chat_template"):
        return None

    normalized = [
        {
            "role": str(message.get("role", "user")),
            "content": content_to_text(message.get("content")),
        }
        for message in messages
    ]
    template = tokenizer.apply_chat_template
    kwargs = {"tokenize": True, "add_generation_prompt": True}
    try:
        return list(template(normalized, **kwargs, enable_thinking=enable_thinking))
    except TypeError:
        pass
    try:
        return list(template(normalized, **kwargs, thinking=enable_thinking))
    except TypeError:
        pass
    return list(template(normalized, **kwargs))


def completion_prompt_to_text(prompt: Any) -> str:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        if not prompt:
            return ""
        if all(isinstance(item, str) for item in prompt):
            if len(prompt) != 1:
                raise OpenAIError("batch prompts are not supported; provide one prompt string")
            return prompt[0]
        raise OpenAIError("token-id prompts are not supported; provide a prompt string")
    raise OpenAIError("'prompt' must be a string")


def tokenize_prompt(tokenizer: Any, prompt: str) -> list[int] | None:
    if not hasattr(tokenizer, "encode"):
        return None
    try:
        return list(tokenizer.encode(prompt, add_special_tokens=False))
    except TypeError:
        return list(tokenizer.encode(prompt))


def request_max_tokens(payload: dict[str, Any], default: int) -> int:
    value = payload.get("max_completion_tokens", payload.get("max_tokens", default))
    try:
        max_tokens = int(value)
    except (TypeError, ValueError) as exc:
        raise OpenAIError("'max_tokens' must be an integer") from exc
    if max_tokens <= 0:
        raise OpenAIError("'max_tokens' must be greater than zero")
    return max_tokens


def request_sampling(payload: dict[str, Any], defaults: ServerConfig) -> dict[str, Any]:
    try:
        temperature = float(payload.get("temperature", defaults.temperature))
        top_p = float(payload.get("top_p", defaults.top_p))
        top_k = int(payload.get("top_k", defaults.top_k))
    except (TypeError, ValueError) as exc:
        raise OpenAIError("'temperature', 'top_p', and 'top_k' must be numeric") from exc

    if temperature < 0.0 or temperature > 2.0:
        raise OpenAIError("'temperature' must be between 0 and 2")
    if top_p <= 0.0 or top_p > 1.0:
        raise OpenAIError("'top_p' must be in the range (0, 1]")
    if top_k <= 0:
        raise OpenAIError("'top_k' must be greater than zero")

    seed = payload.get("seed", defaults.sampling_seed)
    if seed is not None:
        try:
            seed = int(seed)
        except (TypeError, ValueError) as exc:
            raise OpenAIError("'seed' must be an integer") from exc

    return {
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "seed": seed,
        "use_topp": top_p < 1.0,
        "with_mtp": bool(payload.get("with_mtp", defaults.with_mtp)),
    }


def validate_common_request(payload: dict[str, Any]) -> None:
    if payload.get("stream", False):
        raise OpenAIError("streaming responses are not supported yet", status_code=501)
    try:
        n = int(payload.get("n", 1))
    except (TypeError, ValueError) as exc:
        raise OpenAIError("'n' must be an integer") from exc
    if n != 1:
        raise OpenAIError("only n=1 is supported")


def truncate_on_stop(text: str, stop: Any) -> str:
    if stop is None:
        return text
    stops = [stop] if isinstance(stop, str) else list(stop)
    cut = len(text)
    for marker in stops:
        if not isinstance(marker, str) or marker == "":
            continue
        index = text.find(marker)
        if index >= 0:
            cut = min(cut, index)
    return text[:cut]


def token_count(tokenizer: Any, text: str) -> int:
    if hasattr(tokenizer, "encode"):
        try:
            return len(tokenizer.encode(text, add_special_tokens=False))
        except TypeError:
            return len(tokenizer.encode(text))
    return len(text.split())


def openai_error_response(
    message: str,
    error_type: str = "invalid_request_error",
) -> dict[str, Any]:
    return {"error": {"message": message, "type": error_type, "param": None, "code": None}}


class TileRTService:
    """Thin synchronized adapter from OpenAI requests to a TileRT generator."""

    def __init__(self, generator: Any, config: ServerConfig):
        self.generator = generator
        self.config = config
        self.lock = Lock()

    def generate(
        self,
        prompt: str,
        *,
        prompt_tokens: list[int] | None,
        max_tokens: int,
        sampling: dict[str, Any],
        stop: Any,
    ) -> dict[str, Any]:
        with self.lock:
            self.generator.max_new_tokens = max_tokens
            if sampling["seed"] is not None:
                self.generator.sampling_seed = sampling["seed"]
            self.generator.update_sampling_params(
                temperature=sampling["temperature"],
                top_p=sampling["top_p"],
                top_k=sampling["top_k"],
                use_topp=sampling["use_topp"],
            )
            try:
                text, _time_list, _accepted_counts, prompt_len = self.generator.generate(
                    prompt,
                    print_log=False,
                    with_mtp=sampling["with_mtp"],
                    prompt_tokens=prompt_tokens,
                )
            except ValueError as exc:
                raise OpenAIError(str(exc)) from exc

        text = truncate_on_stop(text, stop)
        completion_tokens = token_count(self.generator.tokenizer, text)
        return {
            "text": text,
            "prompt_tokens": prompt_len,
            "completion_tokens": completion_tokens,
            "finish_reason": "length" if completion_tokens >= max_tokens else "stop",
        }

    def cleanup(self) -> None:
        self.generator.cleanup()


def build_service(config: ServerConfig) -> TileRTService:
    from tilert.benchmark.config import get_weights_dir
    from tilert.generate import get_generator

    if config.model not in SUPPORTED_MODELS:
        raise ValueError(f"unsupported model: {config.model!r}")

    model_weights_dir = get_weights_dir(config.model, cli_override=config.model_weights_dir)
    generator = get_generator(
        model_type=config.model,
        max_new_tokens=config.max_new_tokens,
        temperature=config.temperature,
        model_weights_dir=model_weights_dir,
        with_mtp=config.with_mtp,
        top_p=config.top_p,
        top_k=config.top_k,
        enable_thinking=config.enable_thinking,
        sampling_seed=config.sampling_seed,
    )
    if config.use_random_weights:
        if hasattr(generator, "init"):
            generator.init()
        generator.init_random_weights()
    else:
        generator.from_pretrained()
    return TileRTService(generator, config)


def create_app(config: ServerConfig, service: TileRTService | None = None) -> Any:
    try:
        from fastapi import FastAPI
        from fastapi.responses import JSONResponse
    except ImportError as exc:  # pragma: no cover - exercised by runtime users.
        raise RuntimeError("Install the serving dependencies with `pip install 'tilert[serve]'`.") from exc

    app = FastAPI(title="TileRT OpenAI-compatible API")
    app.state.service = service or build_service(config)

    @app.exception_handler(OpenAIError)
    def handle_openai_error(_request: Any, exc: OpenAIError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=openai_error_response(str(exc)))

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        created = int(time.time())
        return {
            "object": "list",
            "data": [
                {
                    "id": config.model,
                    "object": "model",
                    "created": created,
                    "owned_by": "tilert",
                }
            ],
        }

    @app.post("/v1/chat/completions")
    def create_chat_completion(payload: dict[str, Any]) -> dict[str, Any]:
        validate_common_request(payload)
        messages = payload.get("messages")
        if not isinstance(messages, list):
            raise OpenAIError("'messages' must be an array")

        active_service: TileRTService = app.state.service
        prompt = messages_to_prompt(messages)
        prompt_tokens = apply_chat_template(
            active_service.generator.tokenizer,
            messages,
            config.enable_thinking,
        )
        max_tokens = request_max_tokens(payload, config.max_new_tokens)
        sampling = request_sampling(payload, config)
        result = active_service.generate(
            prompt,
            prompt_tokens=prompt_tokens,
            max_tokens=max_tokens,
            sampling=sampling,
            stop=payload.get("stop"),
        )
        created = int(time.time())
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": created,
            "model": str(payload.get("model", config.model)),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": result["text"]},
                    "logprobs": None,
                    "finish_reason": result["finish_reason"],
                }
            ],
            "usage": {
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
                "total_tokens": result["prompt_tokens"] + result["completion_tokens"],
            },
        }

    @app.post("/v1/completions")
    def create_completion(payload: dict[str, Any]) -> dict[str, Any]:
        validate_common_request(payload)
        prompt = completion_prompt_to_text(payload.get("prompt", ""))
        max_tokens = request_max_tokens(payload, config.max_new_tokens)
        sampling = request_sampling(payload, config)
        active_service: TileRTService = app.state.service
        prompt_tokens = tokenize_prompt(active_service.generator.tokenizer, prompt)
        result = active_service.generate(
            prompt,
            prompt_tokens=prompt_tokens,
            max_tokens=max_tokens,
            sampling=sampling,
            stop=payload.get("stop"),
        )
        created = int(time.time())
        return {
            "id": f"cmpl-{uuid.uuid4().hex}",
            "object": "text_completion",
            "created": created,
            "model": str(payload.get("model", config.model)),
            "choices": [
                {
                    "text": result["text"],
                    "index": 0,
                    "logprobs": None,
                    "finish_reason": result["finish_reason"],
                }
            ],
            "usage": {
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
                "total_tokens": result["prompt_tokens"] + result["completion_tokens"],
            },
        }

    @app.on_event("shutdown")
    def shutdown() -> None:
        try:
            app.state.service.cleanup()
        except Exception:
            pass

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve TileRT with an OpenAI-compatible API.")
    parser.add_argument("--model", choices=SUPPORTED_MODELS, default=DEFAULT_MODEL)
    parser.add_argument("--model-weights-dir", default=None)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=256)
    parser.add_argument("--with-mtp", action="store_true")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--sampling-seed", type=int, default=42)
    parser.add_argument("--use-random-weights", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ServerConfig(
        model=args.model,
        model_weights_dir=args.model_weights_dir,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        with_mtp=args.with_mtp,
        enable_thinking=args.enable_thinking,
        sampling_seed=args.sampling_seed,
        use_random_weights=args.use_random_weights,
    )
    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover - exercised by runtime users.
        raise RuntimeError("Install the serving dependencies with `pip install 'tilert[serve]'`.") from exc

    uvicorn.run(create_app(config), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
