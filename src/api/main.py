from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.api import router
from api.model_service import ModelService
from config.settings import load_config


def create_app(model_service: ModelService | None = None) -> FastAPI:
    config = load_config()
    inference = config["inference"]

    service = model_service or ModelService()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        service.load_model()
        app.state.model_service = service
        yield

    app = FastAPI(
        title="API прогнозирования банковского маркетинга",
        description=(
            "Сервис прогнозирования вероятности подписки клиента "
            "на срочный банковский депозит."
        ),
        version=inference["model_version"],
        lifespan=lifespan,
    )

    app.include_router(router)

    return app


app = create_app()
