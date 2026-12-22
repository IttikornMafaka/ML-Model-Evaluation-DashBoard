from fastapi import FastAPI

from src.api.routes.datasets import router as dataset_router

from src.api.routes.experiments import router as experiment_router


app = FastAPI(title="ML Model Evaluation Dashboard",version="1.0.0")


app.include_router(dataset_router)
app.include_router(experiment_router)


@app.get("/health")
def health_check():
    return {"status": "healthy"}