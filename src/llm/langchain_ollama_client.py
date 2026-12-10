import json
import os

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama


OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://localhost:11434",
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "qwen2.5:1.5b",
)


def _build_chain(
    system_prompt: str | None = None,
    model: str | None = None,
    timeout: int = 300,
    response_format: str | None = None,
    options: dict | None = None,
):
    """Build a LangChain prompt-to-Ollama pipeline."""

    messages = []

    if system_prompt:
        # Escape literal braces so LangChain does not interpret
        # JSON examples in the system prompt as template variables.
        escaped_system_prompt = (
            system_prompt
            .replace("{", "{{")
            .replace("}", "}}")
        )

        messages.append(("system", escaped_system_prompt))

    messages.append(("human", "{prompt}"))

    prompt_template = ChatPromptTemplate.from_messages(
        messages
    )

    model_options = options or {}

    llm = ChatOllama(
        model=model or OLLAMA_MODEL,
        base_url=OLLAMA_URL,
        format=response_format,
        temperature=model_options.get("temperature"),
        num_predict=model_options.get("num_predict"),
        sync_client_kwargs={
            "timeout": timeout,
        },
    )

    return prompt_template | llm


def generate_response(
    prompt: str,
    system_prompt: str | None = None,
    model: str | None = None,
    timeout: int = 300,
) -> str:
    """Generate a normal text response through LangChain."""

    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    chain = _build_chain(
        system_prompt=system_prompt,
        model=model,
        timeout=timeout,
    )

    response = chain.invoke({
        "prompt": prompt,
    })

    if not isinstance(response.content, str):
        raise RuntimeError(
            "Ollama returned an unexpected response."
        )

    return response.content


def generate_json(
    prompt: str,
    system_prompt: str | None = None,
    model: str | None = None,
    timeout: int = 300,
) -> dict:
    """Generate a JSON object with one retry for invalid JSON."""

    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    token_limits = [768, 1024]

    last_error = None

    for attempt, token_limit in enumerate(
        token_limits,
        start=1,
    ):
        chain = _build_chain(
            system_prompt=system_prompt,
            model=model,
            timeout=timeout,
            response_format="json",
            options={
                "temperature": 0.1,
                "num_predict": token_limit,
            },
        )

        response = chain.invoke({
            "prompt": prompt,
        })

        try:
            parsed = json.loads(response.content)

            if not isinstance(parsed, dict):
                raise ValueError(
                    "Expected a JSON object from Ollama."
                )

            return parsed

        except (json.JSONDecodeError, ValueError) as error:
            last_error = error

            print(
                f"LangChain Ollama JSON attempt {attempt} "
                f"failed with output limit {token_limit} tokens."
            )

    raise RuntimeError(
        "Ollama could not generate valid JSON after two attempts. "
        "Try a shorter prompt or a model with stronger "
        "structured-output support."
    ) from last_error
