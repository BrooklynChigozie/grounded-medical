import json
import os
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import httpx

from app.explain_demo import app
from app.generation.explainer import (
    MAX_REPORT_CHARS,
    OPENAI_URL,
    Explanation,
    ExplanationError,
)

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "synthetic_explain.json").read_text(
        encoding="utf-8"
    )
)
SECTIONS = {
    "sections": [{"heading": "Test A", "explanation": "The report lists 12 units/L."}]
}


class ExplainRouteTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            )
        )

    async def submit(self, handler, env: dict[str, str]):
        provider = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with (
            patch.dict(os.environ, env, clear=True),
            patch("app.generation.explainer.load_dotenv"),
            patch("app.generation.explainer.httpx.AsyncClient", return_value=provider),
        ):
            return await self.client.post("/explain", json=FIXTURE)

    async def test_provider_options_share_the_response_contract(self) -> None:
        for env, endpoint, key, token_limit, default_model in (
            (
                {"LLM_PROVIDER": "local", "OPENAI_API_KEY": "must-not-reach-local"},
                "http://127.0.0.1:11434/v1/chat/completions",
                None,
                "max_tokens",
                "qwen2.5:1.5b",
            ),
            (
                {
                    "LLM_PROVIDER": "local",
                    "LOCAL_LLM_BASE_URL": "http://127.0.0.1:8888/v1/",
                    "LOCAL_LLM_API_KEY": "local-only",
                    "LOCAL_LLM_MODEL": "other-model",
                },
                "http://127.0.0.1:8888/v1/chat/completions",
                "Bearer local-only",
                "max_tokens",
                "other-model",
            ),
            (
                {
                    "LLM_PROVIDER": "openai",
                    "OPENAI_API_KEY": "openai-only",
                    "LOCAL_LLM_BASE_URL": "http://127.0.0.1:8888/v1/",
                },
                OPENAI_URL,
                "Bearer openai-only",
                "max_completion_tokens",
                "gpt-5.4-mini",
            ),
        ):
            with self.subTest(provider=env["LLM_PROVIDER"], endpoint=endpoint):
                respond = Mock(return_value=self.completion(json.dumps(SECTIONS)))
                response = await self.submit(respond, env)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["sections"], SECTIONS["sections"])
                self.assertEqual(response.json()["verification_status"], "unverified")
                self.assertIn("Not verified", response.json()["notice"])

                respond.assert_called_once()
                request = respond.call_args.args[0]
                self.assertEqual(str(request.url), endpoint)
                self.assertEqual(request.headers.get("authorization"), key)
                payload = json.loads(request.content)
                self.assertEqual(payload["model"], default_model)
                self.assertEqual(payload[token_limit], 2048)
                self.assertEqual(payload["messages"][0]["role"], "system")
                self.assertNotIn(FIXTURE["text"], payload["messages"][0]["content"])
                self.assertEqual(
                    payload["messages"][1], {"role": "user", "content": FIXTURE["text"]}
                )
                response_format = payload["response_format"]
                self.assertEqual(response_format["type"], "json_schema")
                self.assertIs(response_format["json_schema"]["strict"], True)
                self.assertEqual(
                    response_format["json_schema"]["schema"]["required"], ["sections"]
                )
                if env["LLM_PROVIDER"] == "openai":
                    self.assertIs(payload["store"], False)
                else:
                    self.assertNotIn("store", payload)

    async def test_invalid_input_is_rejected_without_echo_or_provider_call(
        self,
    ) -> None:
        private_marker = "SYNTHETIC_PRIVATE_MARKER"
        cases = [
            {},
            {"text": " \n "},
            {"text": 123},
            {"text": private_marker + "x" * MAX_REPORT_CHARS},
            {"text": "valid", "extra": private_marker},
        ]
        service = AsyncMock(return_value=Explanation.model_validate(SECTIONS))
        with patch("app.generation.routes.explain_report", service):
            for body in cases:
                with self.subTest(kind=type(body.get("text")).__name__):
                    response = await self.client.post("/explain", json=body)
                    self.assertEqual(response.status_code, 422)
                    self.assertNotIn(private_marker, response.text)
        service.assert_not_awaited()

    async def test_missing_openai_key_and_invalid_local_url_fail_before_transport(
        self,
    ) -> None:
        for env in (
            {"LLM_PROVIDER": "openai", "OPENAI_API_KEY": ""},
            {"LLM_PROVIDER": "local", "LOCAL_LLM_BASE_URL": "file:///tmp/provider"},
            {"LLM_PROVIDER": "other"},
        ):
            with (
                self.subTest(provider=env["LLM_PROVIDER"]),
                patch.dict(os.environ, env, clear=True),
                patch("app.generation.explainer.load_dotenv"),
                patch("app.generation.explainer.httpx.AsyncClient") as transport,
            ):
                response = await self.client.post("/explain", json=FIXTURE)
                self.assertEqual(response.status_code, 503)
                transport.assert_not_called()

    @staticmethod
    def completion(
        body: str | None, reason: str = "stop", refusal: str | None = None
    ) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": reason,
                        "message": {"content": body, "refusal": refusal},
                    }
                ],
            },
        )

    async def test_invalid_incomplete_and_refused_responses_fail_closed(self) -> None:
        cases = [
            httpx.Response(200, text="not a completion"),
            httpx.Response(200, json={"choices": []}),
            self.completion("not JSON"),
            self.completion('{"sections":[]}'),
            self.completion('{"sections":[{"heading":" ", "explanation":"ok"}]}'),
            self.completion(
                json.dumps({**SECTIONS, "verification_status": "verified"})
            ),
            self.completion(json.dumps(SECTIONS), "length"),
            self.completion(None, refusal="private provider message"),
        ]
        for result in cases:
            with self.subTest(result=result.text):
                response = await self.submit(
                    Mock(return_value=result), {"LLM_PROVIDER": "local"}
                )
                self.assertEqual(response.status_code, 502)
                self.assertNotIn("private provider message", response.text)

    async def test_transport_failures_do_not_leak_upstream_details(self) -> None:
        def timeout(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("private provider message", request=request)

        def offline(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("private provider message", request=request)

        for handler, status in (
            (timeout, 504),
            (offline, 503),
            (lambda _: httpx.Response(429, text="private provider message"), 503),
            (lambda _: httpx.Response(401, text="private provider message"), 502),
        ):
            with self.subTest(status=status):
                response = await self.submit(handler, {"LLM_PROVIDER": "local"})
                self.assertEqual(response.status_code, status)
                self.assertNotIn("private provider message", response.text)

    async def test_provider_error_from_service_reaches_api_client(self) -> None:
        service = AsyncMock(
            side_effect=ExplanationError(504, "The provider timed out.")
        )
        with patch("app.generation.routes.explain_report", service):
            response = await self.client.post("/explain", json=FIXTURE)
        self.assertEqual(response.status_code, 504)
