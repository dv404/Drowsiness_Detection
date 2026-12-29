"""Opt-in session summaries. No camera or landmark input is accepted."""
import json
import os
from pathlib import Path

import httpx
from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, ValidationError

ENV = Path(__file__).with_name(".env")
ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-20b"
PROMPT = (
    "Write a brief DDS session report in plain English. Return JSON with exactly two strings. "
    "summary: one or two sentences about recorded events. Identify simulated sessions when demo is true. "
    "Distinguish model warnings (mlAlerts) from long eye closures (closures). They can overlap. Never add them. "
    "Mouth openings do not establish yawns. peakScore is an uncalibrated score out of 100, never a probability. "
    "tracking: one sentence explaining coverage (the percentage of session time tracked) and any gaps. "
    "Only use supplied measurements. Null means unavailable. Never infer a cause, health, sleep or driving safety. "
    "Do not give advice or include markdown."
)


class Measurements(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    seconds: int = Field(ge=0, le=10_000_000)
    coverage: int = Field(ge=0, le=100)
    closures: int = Field(ge=0, le=10_000_000)
    mouthOpenings: int = Field(ge=0, le=10_000_000)
    mlAlerts: int | None = Field(None, ge=0, le=10_000_000)
    peakScore: int | None = Field(None, ge=0, le=100)
    demo: bool


class Summary(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    summary: str = Field(min_length=1, max_length=600)
    tracking: str = Field(min_length=1, max_length=600)


def settings():
    local = dotenv_values(ENV, interpolate=False)

    def get(name):
        return os.getenv(name, "").strip() or (local.get(name) or "").strip()

    return get("GROQ_API_KEY"), get("GROQ_MODEL") or DEFAULT_MODEL


def payload(data, model):
    body = {
        "model": model, "max_completion_tokens": 1024,
        "messages": [{"role": "system", "content": PROMPT},
                     {"role": "user", "content": data.model_dump_json()}],
        "response_format": {"type": "json_object"},
    }
    if model in {DEFAULT_MODEL, "openai/gpt-oss-120b"}:
        body["reasoning_effort"] = "low"
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "dds_report", "strict": True,
                "schema": {
                    "type": "object", "additionalProperties": False,
                    "properties": {k: {"type": "string"} for k in Summary.model_fields},
                    "required": list(Summary.model_fields),
                },
            },
        }
    return body


async def summarize(data, key, model, transport=None):
    try:
        async with httpx.AsyncClient(timeout=18, transport=transport, follow_redirects=False) as client:
            response = await client.post(ENDPOINT, json=payload(data, model),
                                         headers={"Authorization": f"Bearer {key}"})
        if response.status_code in (401, 403):
            return 502, {"error": "credentials"}
        if response.status_code == 429:
            return 429, {"error": "limit"}
        if not response.is_success:
            return 502, {"error": "provider"}
        text = response.json()["choices"][0]["message"]["content"]
        result = Summary.model_validate_json(text)
        return 200, result.model_dump()
    except httpx.TimeoutException:
        return 504, {"error": "timeout"}
    except (httpx.HTTPError, UnicodeError):
        return 502, {"error": "provider"}
    except (ValidationError, json.JSONDecodeError, KeyError, IndexError, TypeError):
        return 502, {"error": "format"}
