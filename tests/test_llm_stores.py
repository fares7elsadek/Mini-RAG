from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from google.genai import types

from stores.llm.LLMEnum import GeminiEnums, LLMEnums, OpenAIEnums
from stores.llm.LLMFactory import LLMFactory
from stores.llm.providers.GeminiProvider import GeminiProvider
from stores.llm.providers.OpenAIProvider import OpenAiProvider


class TestLLMFactory:
    def test_create_openai_and_gemini(self):
        with (
            patch("stores.llm.providers.OpenAIProvider.OpenAI") as mock_openai,
            patch("stores.llm.providers.GeminiProvider.genai.Client") as mock_genai,
        ):
            factory = LLMFactory()

            openai_provider = factory.create(LLMEnums.OPENAI.value)
            assert isinstance(openai_provider, OpenAiProvider)
            mock_openai.assert_called_once()

            gemini_provider = factory.create(LLMEnums.GEMINI.value)
            assert isinstance(gemini_provider, GeminiProvider)
            mock_genai.assert_called_once()

    @pytest.mark.parametrize("unsupported_provider", ["UNKNOWN", "ANTHROPIC", "", None, "openai"])
    def test_create_unsupported_provider_raises_exception(self, unsupported_provider):
        with (
            patch("stores.llm.LLMFactory.OpenAiProvider") as mock_openai_provider,
            patch("stores.llm.LLMFactory.GeminiProvider") as mock_gemini_provider,
        ):
            factory = LLMFactory()

            with pytest.raises(
                Exception,
                match=f"The app does not support '{unsupported_provider}' LLM provider\\.",
            ):
                factory.create(unsupported_provider)

            mock_openai_provider.assert_not_called()
            mock_gemini_provider.assert_not_called()


class TestOpenAiProvider:
    def _make_provider(self):
        with patch("stores.llm.providers.OpenAIProvider.OpenAI") as mock_openai_cls:
            mock_client = MagicMock()
            mock_openai_cls.return_value = mock_client
            provider = OpenAiProvider(
                api_key="sk-test",
                api_url="https://api.example.com/v1",
                default_input_max_tokens=20,
                default_output_max_tokens=200,
                temperature=0.3,
            )
            mock_openai_cls.assert_called_once_with(
                api_key="sk-test",
                base_url="https://api.example.com/v1",
            )
            return provider, mock_client

    def test_model_setters_process_and_construct_prompt(self):
        provider, _ = self._make_provider()
        provider.set_generation_model("gpt-4o-mini")
        provider.set_embedding_model("text-embedding-3-small", 1536)

        assert provider.generation_model_id == "gpt-4o-mini"
        assert provider.embedding_model_id == "text-embedding-3-small"
        assert provider.embedding_size == 1536

        # Truncates to default_input_max_tokens=20 and strips whitespace
        assert provider.process_txt("   hello world   ") == "hello world"
        assert len(provider.process_txt("a" * 50)) == 20

        msg = provider.construct_prompt("Hi there", OpenAIEnums.USER.value)
        assert msg == {"role": "user", "content": "Hi there"}

    def test_generate_txt_guards_and_happy_path(self):
        provider, mock_client = self._make_provider()

        # Missing generation model
        assert provider.generate_txt("hello") is None

        # Missing client
        provider.set_generation_model("gpt-4o-mini")
        provider.client = None
        assert provider.generate_txt("hello") is None

        # Restore client and test happy path with temperature=0.0 & non-mutated chat_history
        provider.client = mock_client
        mock_client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Answer!"))]
        )

        history = [{"role": "system", "content": "Be brief."}]
        result = provider.generate_txt(
            prompt="What is 2+2?",
            chat_history=history,
            temperature=0.0,
        )
        assert result == "Answer!"
        assert len(history) == 1  # Original list was not mutated

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert call_kwargs["model"] == "gpt-4o-mini"
        assert call_kwargs["max_tokens"] == 200  # default_output_max_tokens
        assert call_kwargs["temperature"] == 0.0
        assert len(call_kwargs["messages"]) == 2

        # Empty choices returns None
        mock_client.chat.completions.create.return_value = SimpleNamespace(choices=[])
        assert provider.generate_txt("hello") is None

    def test_embed_txt_guards_and_happy_path(self):
        provider, mock_client = self._make_provider()

        assert provider.embed_txt("hello") is None

        provider.set_embedding_model("text-embedding-3-small", 3)
        provider.client = None
        assert provider.embed_txt("hello") is None

        provider.client = mock_client
        mock_client.embeddings.create.return_value = SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.1, 0.2, 0.3])]
        )
        assert provider.embed_txt("hello") == [0.1, 0.2, 0.3]

        mock_client.embeddings.create.return_value = SimpleNamespace(data=[])
        assert provider.embed_txt("hello") is None


class TestGeminiProvider:
    def _make_provider(self):
        with patch("stores.llm.providers.GeminiProvider.genai.Client") as mock_genai_cls:
            mock_client = MagicMock()
            mock_genai_cls.return_value = mock_client
            provider = GeminiProvider(
                api_key="gm-test",
                default_input_max_tokens=30,
                default_output_max_tokens=300,
                temperature=0.2,
            )
            return provider, mock_client

    def test_model_setters_and_construct_prompt(self):
        provider, _ = self._make_provider()
        provider.set_generation_model("gemini-2.5-flash")
        provider.set_embedding_model("text-embedding-004", 768)

        assert provider.generation_model_id == "gemini-2.5-flash"
        assert provider.embedding_model_id == "text-embedding-004"
        assert provider.embedding_size == 768

        content = provider.construct_prompt("Hello Gemini", GeminiEnums.USER.value)
        assert isinstance(content, types.Content)
        assert content.role == "user"
        assert content.parts[0].text == "Hello Gemini"
        assert provider.process_txt("  abc  ") == "abc"

    def test_generate_txt_guards_happy_path_and_exception(self):
        provider, mock_client = self._make_provider()

        assert provider.generate_txt("hello") is None

        provider.set_generation_model("gemini-2.5-flash")
        provider.client = None
        assert provider.generate_txt("hello") is None

        provider.client = mock_client
        mock_client.models.generate_content.return_value = SimpleNamespace(text="Gemini reply")
        res = provider.generate_txt("hello", temperature=0.0)
        assert res == "Gemini reply"

        call_kwargs = mock_client.models.generate_content.call_args.kwargs
        assert call_kwargs["model"] == "gemini-2.5-flash"
        assert call_kwargs["config"].max_output_tokens == 300
        assert call_kwargs["config"].temperature == 0.0

        # Empty response text
        mock_client.models.generate_content.return_value = SimpleNamespace(text="")
        assert provider.generate_txt("hello") is None

        # SDK exception caught cleanly
        mock_client.models.generate_content.side_effect = RuntimeError("API down")
        assert provider.generate_txt("hello") is None

    def test_embed_txt_guards_and_happy_path(self):
        provider, mock_client = self._make_provider()

        assert provider.embed_txt("hello") is None

        provider.set_embedding_model("text-embedding-004", 4)
        provider.client = None
        assert provider.embed_txt("hello") is None

        provider.client = mock_client
        mock_client.models.embed_content.return_value = SimpleNamespace(
            embeddings=[SimpleNamespace(values=[0.1, 0.2, 0.3, 0.4])]
        )
        assert provider.embed_txt("hello") == [0.1, 0.2, 0.3, 0.4]

        mock_client.models.embed_content.return_value = SimpleNamespace(embeddings=[])
        assert provider.embed_txt("hello") is None
