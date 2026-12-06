from functools import lru_cache
from typing import Annotated

import uvicorn
from fastapi import Depends, FastAPI

from airfoil_noise.api.predictor import ModelPredictor
from airfoil_noise.api.schemas import PredictionRequest, PredictionResponse
from airfoil_noise.config import load_config

app = FastAPI(
    title="Airfoil Noise API",
    description="API для прогнозирования уровня аэродинамического шума",
    version="0.1.0",
)


@lru_cache
def get_predictor() -> ModelPredictor:
    inference = load_config().inference
    return ModelPredictor(inference.model_path, inference.metadata_path)


Predictor = Annotated[ModelPredictor, Depends(get_predictor)]


@app.get("/health")
def health(predictor: Predictor) -> dict[str, str]:
    return {
        "status": "ok",
        "service": "airfoil-noise-api",
        "model_name": predictor.model_name,
        "preprocessing_version": predictor.preprocessing_version,
        "model_sha256": predictor.model_sha256,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest, predictor: Predictor) -> PredictionResponse:
    prediction = predictor.predict(request.model_dump())

    return PredictionResponse(
        predicted_scaled_sound_pressure=prediction,
        unit="dB",
        model_name=predictor.model_name,
        preprocessing_version=predictor.preprocessing_version,
        model_sha256=predictor.model_sha256,
    )


def main() -> None:
    inference = load_config().inference
    uvicorn.run(app, host=inference.host, port=inference.port)


if __name__ == "__main__":
    main()
