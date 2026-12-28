"""Connect the Pydantic AI OpenAI Chat model to an explicitly selected endpoint."""

import os
from dataclasses import replace

import httpx
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider


def _required(name):
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"Set {name} before making model requests.")
    return value


class LocalQwenModel(OpenAIChatModel):
    def customize_request_parameters(
        self, model_request_parameters: ModelRequestParameters
    ) -> ModelRequestParameters:
        # SGLang enforced the supplied schema in the local runs. Set strict after
        # Pydantic AI builds it so optional fields stay optional.
        params = super().customize_request_parameters(model_request_parameters)
        return replace(params, output_tools=[replace(tool, strict=True) for tool in params.output_tools])


class ChatClient:
    def __init__(self, transport=None, *, local_qwen=False):
        try:
            url = httpx.URL(_required("OPENAI_BASE_URL"))
        except httpx.InvalidURL:
            raise ValueError("Invalid OPENAI_BASE_URL.") from None
        if (
            url.scheme not in {"http", "https"}
            or not url.host
            or url.userinfo
            or url.query
            or url.fragment
            or " " in url.host
            or "%20" in url.host
        ):
            raise ValueError(
                "OPENAI_BASE_URL must be an HTTP(S) base URL without credentials or query parameters."
            )
        self.local_qwen = local_qwen
        # OpenAIProvider handles self-hosted endpoints without authentication.
        if not local_qwen or "OPENAI_API_KEY" in os.environ:
            key = _required("OPENAI_API_KEY")
            if not key.isascii() or not key.isprintable() or key != os.environ["OPENAI_API_KEY"]:
                raise ValueError("OPENAI_API_KEY must contain printable ASCII characters.")
        self.url = str(url)
        self.http = httpx.AsyncClient(
            timeout=httpx.Timeout(600, connect=10) if local_qwen else 120,
            follow_redirects=False,
            trust_env=False,
            transport=transport,
        )
        self.provider = OpenAIProvider(base_url=self.url, http_client=self.http)
        if local_qwen:
            self.provider.client.max_retries = 4

    def model(self, name):
        if self.local_qwen:
            return LocalQwenModel(
                name,
                provider=self.provider,
                settings={
                    "temperature": 0.0,
                    "top_p": 0.1,
                    "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
                },
            )
        return OpenAIChatModel(name, provider=self.provider)

    async def aclose(self):
        await self.http.aclose()
