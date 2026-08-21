"""One typed Vertex boundary; retries and call budgets belong to the caller."""

import json
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Literal

from google import genai
from google.genai import types
from langsmith import traceable
from pydantic import BaseModel, TypeAdapter, ValidationError

from backend.config import settings

_THINKING_LEVEL_MODELS = {"gemini-3.8-flash"}
type ThinkingLevel = Literal["MINIMAL", "LOW", "MEDIUM", "HIGH"]


def supports_thinking_level(model: str) -> bool:
    return model.rsplit("/", 1)[-1] in _THINKING_LEVEL_MODELS


@dataclass(frozen=True)
class PreparedModelRequest[T: BaseModel]:
    """Detached immutable wire inputs; parsed views are fresh copies for inspection."""
    response_model: type[T]
    system: str
    payload_json: str
    model: str
    schema_json: str
    schema_format: str
    output_limit: int
    images: tuple[bytes, ...]
    reference_decoder: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    thinking_level: ThinkingLevel | None = None

    @property
    def payload(self) -> dict[str, object]:
        return dict(json.loads(self.payload_json))

    @property
    def schema(self) -> dict[str, Any]:
        return dict(json.loads(self.schema_json))


def prepare[T: BaseModel](
    schema: type[T], system: str, payload: dict[str, object], model: str, *,
    images: list[bytes] | None = None, max_output_tokens: int = 32768,
    encoded_schema: dict[str, Any] | None = None,
    schema_format: str = "response_schema",
    reference_decoder: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    thinking_level: ThinkingLevel | None = None,
) -> PreparedModelRequest[T]:
    return PreparedModelRequest(
        schema, system, json.dumps(payload, ensure_ascii=False), model,
        json.dumps(encoded_schema if encoded_schema is not None else provider_schema(schema)),
        schema_format, max_output_tokens, tuple(images or ()), reference_decoder, thinking_level,
    )


@dataclass(frozen=True)
class ProviderObservation:
    raw: str | None
    metrics: dict[str, Any]


class ProviderResponseError(ValueError):
    def __init__(self, message: str, observation: ProviderObservation):
        self._provider_observation = observation
        super().__init__(message)


class InvalidModelOutput(ValueError):
    def __init__(self, raw: str, error: ValidationError, observation: ProviderObservation | None = None):
        self.raw = raw
        self._provider_observation = observation
        errors = error.errors(include_url=False, include_input=False)
        super().__init__(json.dumps(errors, ensure_ascii=False, default=str))


def response_artifacts(value: object) -> tuple[str | None, dict[str, Any]]:
    """Only report raw text and usage actually observed at the provider boundary."""
    observation = getattr(value, "_provider_observation", None)
    if isinstance(observation, ProviderObservation):
        return observation.raw, deepcopy(observation.metrics)
    return None, {}


def _observe(
    response: types.GenerateContentResponse, model: str, limit: int,
    thinking_config: types.ThinkingConfig | None = None,
    schema_format: str = "response_schema",
) -> ProviderObservation:
    raw = response.text
    usage = response.usage_metadata.model_dump(mode="json", exclude_none=True) if response.usage_metadata else None
    candidates = [
        candidate.model_dump(mode="json", include={"index", "finish_reason", "finish_message"})
        for candidate in response.candidates or []
    ]
    first = candidates[0] if candidates else {}
    return ProviderObservation(raw, {
        "provider_response_id": response.response_id,
        "provider_model_version": response.model_version,
        "requested_model": model,
        "output_limit": limit,
        "provider_schema_format": schema_format,
        "thinking_config": thinking_config.model_dump(mode="json", exclude_none=True) if thinking_config else None,
        "thinking_limit_kind": "level" if thinking_config else "provider_default",
        "finish_reason": first.get("finish_reason"),
        "finish_message": first.get("finish_message"),
        "candidate_finishes": candidates,
        "usage": usage,
        "input_tokens": (usage or {}).get("prompt_token_count"),
        "output_tokens": (usage or {}).get("candidates_token_count"),
        "reasoning_tokens": (usage or {}).get("thoughts_token_count"),
        "total_tokens": (usage or {}).get("total_token_count"),
        "cached_input_tokens": (usage or {}).get("cached_content_token_count"),
        "response_bytes": len(raw.encode()) if raw is not None else None,
        "response_text_hash": sha256(raw.encode()).hexdigest() if raw is not None else None,
    })


def provider_schema(schema: type[BaseModel]) -> dict[str, Any]:
    return encode_schema(schema.model_json_schema())


def encode_schema(
    native: dict[str, Any], *, choices: dict[str, list[str]] | None = None,
    schema_format: str = "response_schema",
) -> dict[str, Any]:
    """Encode provider-supported JSON constructs without domain policy."""
    definitions = native.get("$defs", {})
    shared_definitions = schema_format == "response_json_schema"

    omitted = {
        "title",
        "additionalProperties",
        "default",
        "format",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "maxItems",
    }
    if not shared_definitions:
        omitted.add("$defs")

    def convert(value: Any) -> Any:
        if isinstance(value, list):
            return [convert(item) for item in value]
        if not isinstance(value, dict):
            return value
        if "$ref" in value:
            if shared_definitions:
                # The JSON Schema transport accepts standalone local references.
                return {"$ref": value["$ref"]}
            name = value["$ref"].split("/")[-1]
            return convert(definitions[name])
        converted = {
            key: convert(item) for key, item in value.items() if key not in omitted and key != "const"
        }
        if "const" in value:
            converted["enum"] = [value["const"]]
        if choices:
            for name, field in converted.get("properties", {}).items():
                if name not in choices:
                    continue
                options = choices[name]
                if field.get("type") == "array":
                    if options:
                        field["items"] = {"type": "string", "enum": options}
                    else:
                        field["maxItems"] = 0
                elif field.get("type") == "string" and options:
                    field["enum"] = options
        return converted

    result: dict[str, Any] = convert(native)
    return result


@traceable(name="structured-model", run_type="llm")
def structured[T: BaseModel](request: PreparedModelRequest[T]) -> T:
    schema, system, model = request.response_model, request.system, request.model
    max_output_tokens = request.output_limit
    level = request.thinking_level
    thinking = None
    if level is not None:
        if not supports_thinking_level(model):
            raise ValueError("The selected model does not support a thinking level.")
        thinking = types.ThinkingConfig(thinking_level=types.ThinkingLevel(level), include_thoughts=False)
    schema_format = request.schema_format
    encoded_schema = request.schema
    config = settings()
    with genai.Client(
        vertexai=True,
        project=config.vertex_project or None,
        location=config.vertex_location,
        http_options=types.HttpOptions(
            api_version="v1",
            timeout=config.model_timeout_seconds * 1000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    ) as client:
        response = client.models.generate_content(
            model=model,
            contents=[
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(text=request.payload_json),
                        *[types.Part.from_bytes(data=data, mime_type="image/png") for data in request.images],
                    ],
                )
            ],
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=0,
                max_output_tokens=max_output_tokens,
                response_mime_type="application/json",
                response_schema=encoded_schema if schema_format == "response_schema" else None,
                response_json_schema=encoded_schema if schema_format == "response_json_schema" else None,
                thinking_config=thinking,
            ),
        )
    observation = _observe(response, model, max_output_tokens, thinking, schema_format)
    if not observation.raw:
        raise ProviderResponseError("The model returned no structured response.", observation)
    if len(observation.raw.encode()) > 2 * 1024 * 1024:
        raise ProviderResponseError("The model result exceeded the 2 MiB report limit.", observation)
    try:
        if request.reference_decoder is None:
            value = schema.model_validate_json(observation.raw)
        else:
            wire_values = TypeAdapter(dict[str, Any]).validate_json(observation.raw)
            value = schema.model_validate(request.reference_decoder(wire_values))
    except ValidationError as error:
        raise InvalidModelOutput(observation.raw, error, observation) from error
    except ValueError as error:
        raise ProviderResponseError("Invalid reference selection: " + str(error), observation) from error
    # Undeclared private attributes are absent from Pydantic schemas and dumps.
    # Each response owns its observation; no process-global request state exists.
    object.__setattr__(value, "_provider_observation", observation)
    return value
