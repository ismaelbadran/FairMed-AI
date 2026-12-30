"""FairMed AI backend (FastAPI). Run:  .\\.venv\\Scripts\\python.exe -m uvicorn backend.main:app --reload --port 8000

Serves frozen research models; never trains, never reads the test set, never stores or logs inputs."""
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .routes.api import router
from .routes.extra import router as extra_router
from .services.chosen import Chosen
from .services.final import Final
from .services.registry import Registry

log = logging.getLogger("fairmed")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.registry = Registry()
    app.state.final = Final(app.state.registry)
    app.state.chosen = Chosen(app.state.registry)
    yield


app = FastAPI(title="FairMed AI API", version="1.0.0", lifespan=lifespan,
              description="Academic research prototype. Not a clinical tool; scores are not calibrated medical probabilities.")
origins = [o.strip() for o in os.getenv("FRONTEND_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["Content-Type"])
app.include_router(router)
app.include_router(extra_router)


def _err(status: int, code: str, message: str, details=None):
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message, "details": details}})


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    # report field + reason only; never echo the submitted values
    details = [{"field": ".".join(str(p) for p in e["loc"] if p != "body"), "problem": e["msg"], "type": e["type"]} for e in exc.errors()]
    return _err(422, "invalid_input", "The request failed validation.", details)


@app.exception_handler(HTTPException)
async def http_handler(request: Request, exc: HTTPException):
    return _err(exc.status_code, "not_found" if exc.status_code == 404 else "http_error", str(exc.detail))


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception("unhandled error on %s", request.url.path)       # path only, no request body
    return _err(500, "internal_error", "Internal server error.")
