from __future__ import annotations

import secrets
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import Settings, load_settings
from app.fedavg import run_fedavg_simulation
from app.logger import get_logger
from app.security import FLAuthManager, SlidingRateLimiter
from app.storage import FLStore


class AuthRequest(BaseModel):
    api_key: str = Field(..., min_length=8, max_length=256)


class SimulationRequest(BaseModel):
    num_nodes: int = Field(default=5, ge=2, le=20)
    rounds: int = Field(default=8, ge=1, le=40)
    local_epochs: int = Field(default=3, ge=1, le=10)
    learning_rate: float = Field(default=0.35, ge=0.01, le=2.0)
    dp_noise: float = Field(default=0.02, ge=0.0, le=0.5)


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    cfg = custom_settings or load_settings()
    logger = get_logger("federated-learning-simulator", cfg.log_level)
    store = FLStore(cfg.data_dir)
    auth = FLAuthManager(cfg.fl_api_key, cfg.session_secret)
    limiter = SlidingRateLimiter(cfg.rate_limit_rpm, 60)

    app = FastAPI(title="Federated Learning Simulator", version="1.0.0")
    app.state.store = store
    app.state.settings = cfg

    @app.middleware("http")
    async def security_and_throttle(request: Request, call_next) -> Response:
        if request.url.path.startswith("/api/"):
            ip = request.client.host if request.client else "unknown"
            if not limiter.allow(ip):
                return JSONResponse(status_code=429, content={"error": "Rate limit exceeded"})
        response = await call_next(request)
        response.headers["X-Request-ID"] = secrets.token_hex(6)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
            "connect-src 'self'; frame-ancestors 'none'"
        )
        return response

    def require_operator(
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None),
    ) -> str:
        if x_api_key and auth.verify_api_key(x_api_key.strip()):
            return "api-key-fl"
        if authorization and authorization.lower().startswith("bearer "):
            claims = auth.verify_jwt(authorization[7:].strip())
            if claims:
                return str(claims.get("sub", "fl-coordinator"))
        raise HTTPException(status_code=401, detail="Coordinator authentication required (Bearer JWT or X-API-Key)")

    def health_payload() -> JSONResponse:
        try:
            store.ping()
            return JSONResponse(
                status_code=200,
                content={"status": "ok", "service": "federated-learning-simulator", "version": "v1.0.0"},
            )
        except Exception as exc:
            logger.error("health check error: %s", exc)
            return JSONResponse(status_code=503, content={"status": "degraded"})

    @app.get("/healthz")
    def healthz():
        return health_payload()

    @app.get("/readyz")
    def readyz():
        return health_payload()

    @app.get("/api/health")
    def api_health():
        return health_payload()

    @app.post("/api/auth/session")
    def create_session(req: AuthRequest):
        if not auth.verify_api_key(req.api_key.strip()):
            store.record_event("anonymous", "AUTH_FAILURE", "invalid FL coordinator key")
            raise HTTPException(status_code=401, detail="Invalid coordinator API key")
        token = auth.issue_jwt()
        store.record_event("fl-coordinator", "AUTH_SUCCESS", "issued HS256 JWT")
        return {"token": token, "actor": "fl-coordinator", "expires_in": 28800}

    @app.post("/api/simulations", status_code=201)
    def execute_simulation(req: SimulationRequest, actor: str = Depends(require_operator)):
        rep = run_fedavg_simulation(**req.model_dump())
        saved = store.save_run(rep)
        store.record_event(actor, "FEDAVG_RUN", f"nodes={req.num_nodes} rounds={req.rounds} acc={saved['final_accuracy']}%")
        logger.info("completed FedAvg run id=%s acc=%.2f%%", saved["id"], saved["final_accuracy"])
        return saved

    @app.get("/api/simulations")
    def list_simulations(actor: str = Depends(require_operator)):
        return {"runs": store.list_runs(25)}

    static_dir = Path(__file__).resolve().parent.parent / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

        @app.get("/")
        def serve_index():
            return FileResponse(str(static_dir / "index.html"))

    return app
