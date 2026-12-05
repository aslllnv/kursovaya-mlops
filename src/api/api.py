from fastapi import APIRouter, HTTPException, Request

from api.schemas import PredictionRequest, PredictionResponse


router = APIRouter()


@router.get("/health")
def health(request: Request):
    model_service = request.app.state.model_service

    return {
        "status": "ok",
        "model_loaded": model_service.model is not None,
        "model_version": model_service.model_version,
    }


@router.post("/predict", response_model=PredictionResponse)
def predict(
    payload: PredictionRequest,
    request: Request,
):
    model_service = request.app.state.model_service

    try:
        features = payload.model_dump(by_alias=True)
        result = model_service.predict(features)
        return PredictionResponse(**result)
    except RuntimeError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error),
        ) from error
