import os
import threading
from contextlib import asynccontextmanager
from typing import Annotated, Literal, Optional, Union

from fastapi import FastAPI
from pydantic import BaseModel, Field, model_validator

from inference import load_model, systemone

ADAPTER_PATH = os.environ.get("ADAPTER_PATH", "lora_adapter")


class Question(BaseModel):
    type: Literal["noul", "choice", "score"]
    instructions: str
    criteria: Optional[Union[dict[str, str], list[str]]] = None

    @model_validator(mode="after")
    def check_criteria(self):
        if self.type == "choice":
            if not isinstance(self.criteria, dict):
                raise ValueError("choice: criteria must be a dict {key: description}")
            if not 2 <= len(self.criteria) <= 26:
                raise ValueError("choice: criteria must have 2-26 options")
        elif self.type == "score":
            if not isinstance(self.criteria, list):
                raise ValueError("score: criteria must be a list of levels")
            if not 2 <= len(self.criteria) <= 10:
                raise ValueError("score: criteria must have 2-10 levels")
        return self


class SystemOneRequest(BaseModel):
    model: str = "jev-latest"
    state: str
    questions: dict[str, Question] = Field(min_length=1)



class NoulAnswer(BaseModel):
    type: Literal["noul"]
    noul: float


class ChoiceAnswer(BaseModel):
    type: Literal["choice"]
    choice: str
    probabilities: dict[str, float]
    confidence: float


class ScoreAnswer(BaseModel):
    type: Literal["score"]
    score: float
    confidence: float
    probabilities: dict[str, float]
    legend: dict[str, str]


Answer = Annotated[Union[NoulAnswer, ChoiceAnswer, ScoreAnswer], Field(discriminator="type")]


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int


class SystemOneResponse(BaseModel):
    model: str
    answers: dict[str, Answer]
    usage: Usage



state = {}
model_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app):
    state["tokenizer"], state["model"] = load_model(ADAPTER_PATH)
    yield
    state.clear()


def run_model(request):
    with model_lock:
        return systemone(state["tokenizer"], state["model"], request)


app = FastAPI(title="System One", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/v1/systemone", response_model=SystemOneResponse)
def systemone_endpoint(request: SystemOneRequest):
    return run_model(request.model_dump())
