import json
import os
import urllib.error
import urllib.request


OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://localhost:11434"
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "qwen2.5:1.5b"
)


def _send_request(
    messages: list[dict],
    model: str | None = None,
    response_format: str | None = None,
    options: dict | None = None,
    timeout: int = 300,
) -> dict:

    payload = {
        "model": model or OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
    }

    if response_format:
        payload["format"] = response_format

    if options:
        payload["options"] = options

    request = urllib.request.Request(
        url=f"{OLLAMA_URL}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=timeout,
        ) as response:
            return json.loads(
                response.read().decode("utf-8")
            )

    except urllib.error.HTTPError as error:
        details = error.read().decode(
            "utf-8",
            errors="replace",
        )
        raise RuntimeError(
            f"Ollama HTTP error {error.code}: {details}"
        ) from error

    except urllib.error.URLError as error:
        raise RuntimeError(
            f"Could not connect to Ollama at {OLLAMA_URL}. "
            "Check whether the Ollama service is running."
        ) from error

    except (KeyError, json.JSONDecodeError) as error:
        raise RuntimeError(
            "Ollama returned an unexpected response."
        ) from error


def _build_messages(
    prompt: str,
    system_prompt: str | None = None,
) -> list[dict]:

    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    messages = []

    if system_prompt:
        messages.append({
            "role": "system",
            "content": system_prompt,
        })

    messages.append({
        "role": "user",
        "content": prompt,
    })

    return messages


def generate_response(
    prompt: str,
    system_prompt: str | None = None,
    model: str | None = None,
    timeout: int = 300,
) -> str:

    messages = _build_messages(
        prompt,
        system_prompt,
    )

    result = _send_request(
        messages=messages,
        model=model,
        timeout=timeout,
    )

    try:
        return result["message"]["content"]

    except KeyError as error:
        raise RuntimeError(
            "Ollama returned an unexpected response."
        ) from error


def generate_json(
    prompt: str,
    system_prompt: str | None = None,
    model: str | None = None,
    timeout: int = 300,
) -> dict:

    messages = _build_messages(
        prompt,
        system_prompt,
    )

    # Retry once with a larger output allowance if needed.
    token_limits = [768, 1024]

    last_error = None

    for attempt, token_limit in enumerate(token_limits, start=1):

        result = _send_request(
            messages=messages,
            model=model,
            response_format="json",
            options={
                "temperature": 0.1,
                "num_predict": token_limit,
            },
            timeout=timeout,
        )

        try:
            content = result["message"]["content"]
            parsed = json.loads(content)

            if not isinstance(parsed, dict):
                raise ValueError(
                    "Expected a JSON object from Ollama."
                )

            return parsed

        except (KeyError, json.JSONDecodeError, ValueError) as error:

            last_error = error

            print(
                f"Ollama JSON attempt {attempt} failed "
                f"with output limit {token_limit} tokens."
            )

    raise RuntimeError(
        "Ollama could not generate valid JSON after two attempts. "
        "Try a shorter prompt or a model with stronger structured-output support."
    ) from last_error
