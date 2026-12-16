"""Project milestone (Lab 10): deployed prototype.

    cd project && uvicorn serve:app --port 8001
    curl -X POST localhost:8001/predict -H 'content-type: application/json' -d @example_request.json

The preprocessor and the model are loaded once at start-up; one request = one raw census record.
"""
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from model import Predictor


class Record(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    age: int = Field(ge=17, le=90)
    workclass: str
    fnlwgt: int = Field(ge=0)
    education: str
    education_num: int = Field(alias="education-num", ge=1, le=16)
    marital_status: str = Field(alias="marital-status")
    occupation: str
    relationship: str
    race: str
    sex: str
    capital_gain: int = Field(alias="capital-gain", ge=0)
    capital_loss: int = Field(alias="capital-loss", ge=0)
    hours_per_week: int = Field(alias="hours-per-week", ge=1, le=99)
    native_country: str = Field(alias="native-country")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = Predictor()
    app.state.started = time.time()
    yield


app = FastAPI(title="Income classifier (project prototype)", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def bad_request(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=400, content={"error": "invalid record", "details": [
        f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()]})


@app.get("/health")
def health():
    return {"status": "ok", "threshold": app.state.predictor.threshold, "uptime_s": time.time() - app.state.started}


@app.post("/predict")
def predict(record: Record):
    t0 = time.perf_counter()
    pred = app.state.predictor
    # Lab 11 hardening: spelling variants are mapped to the training vocabulary, unknown values are rejected
    # instead of being silently encoded as an all-zero one-hot vector.
    records, unknown = pred.normalizer.normalize([record.model_dump(by_alias=True)])
    if unknown:
        return JSONResponse(status_code=400, content={"error": "invalid record", "details": [
            f"body.{col}: unknown value {val!r}; allowed: {', '.join(pred.normalizer.allowed(col))}"
            for _, col, val in unknown]})
    out = pred.predict(records)[0]
    return {**out, "latency_ms": (time.perf_counter() - t0) * 1000}
