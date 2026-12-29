import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from backend import summary
from backend.server import create_app


DATA = dict(seconds=20, coverage=95, closures=1, mouthOpenings=1, mlAlerts=1, peakScore=99, demo=True)
TEXT = dict(summary="One model warning in this demo.", tracking="95% tracking coverage.")


class BackendTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / ".env"
        self.calls = []
        self.response = httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(TEXT)}}]})
        self.enterContext(patch.object(summary, "ENV", self.file))
        self.enterContext(patch.dict(os.environ, {"GROQ_API_KEY": "", "GROQ_MODEL": ""}))

        def fake(request):
            self.calls.append(request)
            if isinstance(self.response, Exception):
                raise self.response
            return self.response

        self.url = "http://127.0.0.1:4173"
        app = create_app(transport=httpx.MockTransport(fake))
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=self.url)
        )

    async def post(self, data=DATA, origin=None):
        return await self.client.post("/api/summary", json=data, headers={"Origin": origin or self.url})

    async def test_key_reload_and_rate_limit(self):
        self.assertEqual((await self.client.get("/api/status")).json(), {"ai": False})
        self.assertEqual((await self.post()).status_code, 503)
        self.file.write_text('GROQ_API_KEY="test-only"\n')
        self.assertEqual((await self.client.get("/api/status")).json(), {"ai": True})
        self.assertEqual((await self.post()).json(), TEXT)
        self.assertEqual((await self.post()).status_code, 429)
        self.assertEqual(len(self.calls), 1)
        request = self.calls[0]
        self.assertEqual(str(request.url), summary.ENDPOINT)
        self.assertEqual(request.headers["Authorization"], "Bearer test-only")
        self.assertNotIn(b"test-only", request.content)
        body = json.loads(request.content)
        self.assertTrue(body["response_format"]["json_schema"]["strict"])
        self.assertEqual(json.loads(body["messages"][-1]["content"]), DATA)

    async def test_browser_assets_and_privacy(self):
        self.assertIn("Drowsiness Detection System", (await self.client.get("/")).text)
        self.assertIn("javascript", (await self.client.get("/app.mjs")).headers["content-type"])
        for path in ("/.env", "/backend/.env", "/backend/server.py", "/data/processed/windows.json"):
            self.assertEqual((await self.client.get(path)).status_code, 404)
        self.assertEqual((await self.client.get("/", headers={"host": "example.org"})).status_code, 400)

    async def test_only_numeric_measurements_and_demo_flag(self):
        self.file.write_text("GROQ_API_KEY=test-only")
        for extra in (dict(video="private"), dict(peakScore=110), dict(coverage=-1),
                      dict(mlAlerts="1"), dict(demo=1), dict(closures=False)):
            self.assertEqual((await self.post(DATA | extra)).status_code, 400)
        self.assertEqual((await self.post(origin="https://example.org")).status_code, 403)
        self.assertEqual((await self.post({"extra": "x" * 520})).status_code, 413)
        self.assertFalse(self.calls)

    async def test_bad_provider_output_is_contained(self):
        self.file.write_text("GROQ_API_KEY=test-only")
        with patch("backend.server.monotonic", side_effect=range(0, 200, 10)):
            for status, code in [(401, "credentials"), (429, "limit"), (500, "provider"), (200, "format")]:
                self.response = httpx.Response(status, text="private provider message")
                self.assertEqual((await self.post()).json(), {"error": code})
            self.response = httpx.ReadTimeout("timeout")
            self.assertEqual((await self.post()).status_code, 504)
