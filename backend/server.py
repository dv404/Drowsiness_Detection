"""Run from the project root with python -m backend.server."""
import os
from pathlib import Path
from time import monotonic

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .summary import Measurements, settings, summarize

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"


def create_app(config=settings, transport=None):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
    next_request = 0.0

    @app.middleware("http")
    async def headers(request: Request, call_next):
        path = request.url.path
        if any(part.startswith(".") for part in path.split("/")):
            return JSONResponse({}, status_code=404)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Permissions-Policy"] = "camera=(self), microphone=()"
        response.headers["Cache-Control"] = "no-store" if path.startswith("/api/") else "no-cache"
        return response

    @app.get("/api/status")
    async def status():
        return {"ai": bool(config()[0])}

    @app.post("/api/summary")
    async def report(request: Request):
        nonlocal next_request
        origin = f"{request.url.scheme}://{request.headers['host']}"
        if (request.headers.get("origin") != origin or
                request.headers.get("content-type", "").split(";")[0] != "application/json"):
            return JSONResponse({}, status_code=403)
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > 512:
                return JSONResponse({}, status_code=413)
            body.extend(chunk)
        try:
            data = Measurements.model_validate_json(body)
        except ValidationError:
            return JSONResponse({"error": "input"}, status_code=400)
        key, model = config()
        if not key:
            return JSONResponse({"error": "setup"}, status_code=503)
        if monotonic() < next_request:
            return JSONResponse({"error": "limit"}, status_code=429)
        next_request = monotonic() + 5
        code, result = await summarize(data, key, model, transport)
        return JSONResponse(result, status_code=code)

    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
    return app


app = create_app()
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT", "4173")), proxy_headers=False)
