import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.llm.langchain_ollama_client import (
    _build_chain,
    generate_json,
    generate_response,
)


class TestLangChainOllamaClient(unittest.TestCase):

    @patch("src.llm.langchain_ollama_client._build_chain")
    def test_generate_json_returns_dictionary(self, mock_build_chain):
        expected = {
            "plain_language_explanation": "Test explanation",
            "observations": ["Test observation"],
            "limitations": ["Test limitation"],
        }

        mock_chain = mock_build_chain.return_value
        mock_chain.invoke.return_value = SimpleNamespace(
            content=json.dumps(expected)
        )

        result = generate_json(
            prompt="Explain this result.",
            system_prompt="You are an assistant.",
        )

        self.assertEqual(result, expected)
        self.assertEqual(mock_chain.invoke.call_count, 1)

        mock_chain.invoke.assert_called_once_with({
            "prompt": "Explain this result."
        })

    @patch("src.llm.langchain_ollama_client._build_chain")
    def test_generate_json_retries_with_larger_token_limit(
        self,
        mock_build_chain,
    ):
        expected = {"result": "valid"}

        first_chain = SimpleNamespace(
            invoke=lambda values: SimpleNamespace(
                content="invalid JSON"
            )
        )

        second_chain = SimpleNamespace(
            invoke=lambda values: SimpleNamespace(
                content=json.dumps(expected)
            )
        )

        mock_build_chain.side_effect = [
            first_chain,
            second_chain,
        ]

        result = generate_json("Test prompt")

        self.assertEqual(result, expected)
        self.assertEqual(mock_build_chain.call_count, 2)

        first_options = mock_build_chain.call_args_list[0].kwargs[
            "options"
        ]
        second_options = mock_build_chain.call_args_list[1].kwargs[
            "options"
        ]

        self.assertEqual(first_options["num_predict"], 768)
        self.assertEqual(second_options["num_predict"], 1024)

    @patch("src.llm.langchain_ollama_client._build_chain")
    def test_generate_json_rejects_non_object_json(
        self,
        mock_build_chain,
    ):
        mock_chain = mock_build_chain.return_value
        mock_chain.invoke.return_value = SimpleNamespace(
            content='["not", "an", "object"]'
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "valid JSON after two attempts",
        ):
            generate_json("Test prompt")

        self.assertEqual(mock_build_chain.call_count, 2)

    @patch("src.llm.langchain_ollama_client._build_chain")
    def test_generate_json_rejects_invalid_json_after_two_attempts(
        self,
        mock_build_chain,
    ):
        mock_chain = mock_build_chain.return_value
        mock_chain.invoke.return_value = SimpleNamespace(
            content="not JSON"
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "valid JSON after two attempts",
        ):
            generate_json("Test prompt")

        self.assertEqual(mock_build_chain.call_count, 2)

    @patch("src.llm.langchain_ollama_client._build_chain")
    def test_generate_response_returns_text(self, mock_build_chain):
        mock_chain = mock_build_chain.return_value
        mock_chain.invoke.return_value = SimpleNamespace(
            content="Generated response"
        )

        result = generate_response(
            prompt="Say hello.",
            system_prompt="Be concise.",
        )

        self.assertEqual(result, "Generated response")

    @patch("src.llm.langchain_ollama_client._build_chain")
    def test_empty_json_prompt_is_rejected(self, mock_build_chain):
        with self.assertRaisesRegex(
            ValueError,
            "Prompt cannot be empty",
        ):
            generate_json(" ")

        mock_build_chain.assert_not_called()

    @patch("src.llm.langchain_ollama_client._build_chain")
    def test_empty_text_prompt_is_rejected(self, mock_build_chain):
        with self.assertRaisesRegex(
            ValueError,
            "Prompt cannot be empty",
        ):
            generate_response(" ")

        mock_build_chain.assert_not_called()

    @patch("src.llm.langchain_ollama_client.ChatOllama")
    @patch("src.llm.langchain_ollama_client.ChatPromptTemplate")
    def test_build_chain_configures_ollama(
        self,
        mock_prompt_template,
        mock_chat_ollama,
    ):
        prompt = mock_prompt_template.from_messages.return_value
        llm = mock_chat_ollama.return_value
        prompt.__or__.return_value = "test-chain"

        result = _build_chain(
            system_prompt="System instructions",
            model="qwen2.5:1.5b",
            timeout=120,
            response_format="json",
            options={
                "temperature": 0.1,
                "num_predict": 768,
            },
        )

        self.assertEqual(result, "test-chain")

        mock_prompt_template.from_messages.assert_called_once_with([
            ("system", "System instructions"),
            ("human", "{prompt}"),
        ])

        mock_chat_ollama.assert_called_once_with(
            model="qwen2.5:1.5b",
            base_url="http://localhost:11434",
            format="json",
            temperature=0.1,
            num_predict=768,
            sync_client_kwargs={
                "timeout": 120,
            },
        )

        prompt.__or__.assert_called_once_with(llm)


if __name__ == "__main__":
    unittest.main()
