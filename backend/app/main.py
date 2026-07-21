from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import get_settings
from app.core.exceptions import AppException, app_exception_handler
from app.core.logging import configure_logging, get_logger
from app.api.v1.routes import auth as auth_routes

from contextlib import asynccontextmanager

from app.ml.inference.crop_predictor import CropPredictor
from app.api.v1.routes import auth as auth_routes, crop as crop_routes

settings = get_settings()
configure_logging()
logger = get_logger(__name__)

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    debug=settings.DEBUG,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_exception_handler(AppException, app_exception_handler)


@app.get("/health", tags=["System"])
async def health_check() -> dict:
    """Basic liveness check — proves the app boots and settings load."""
    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "environment": settings.ENVIRONMENT,
    }


@app.on_event("startup")
async def on_startup() -> None:
    logger.info(f"Starting {settings.APP_NAME} in {settings.ENVIRONMENT} mode")
    
app.include_router(auth_routes.router, prefix=settings.API_V1_PREFIX)

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading ML models into memory...")
    app.state.crop_predictor = CropPredictor(models_dir=settings.MODELS_DIR)
    logger.info("Crop recommendation model loaded.")
    yield
    logger.info("Shutting down...")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    debug=settings.DEBUG,
    lifespan=lifespan,
)

# ... (middleware, exception handler as before)

app.include_router(auth_routes.router, prefix=settings.API_V1_PREFIX)
app.include_router(crop_routes.router, prefix=settings.API_V1_PREFIX)

from supabase import create_client
from app.ml.inference.disease_predictor import DiseasePredictor
from app.api.v1.routes import disease as disease_routes

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading ML models into memory...")
    app.state.crop_predictor = CropPredictor(models_dir=settings.MODELS_DIR)
    app.state.disease_predictor = DiseasePredictor(models_dir=settings.MODELS_DIR)
    app.state.supabase_client = create_client(settings.SUPABASE_URL, settings.SUPABASE_SERVICE_ROLE_KEY)
    logger.info("All models loaded.")
    yield

# register router
app.include_router(disease_routes.router, prefix=settings.API_V1_PREFIX)