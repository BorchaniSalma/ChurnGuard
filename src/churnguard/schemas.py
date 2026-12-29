"""
The API's requests and answers, validated by pydantic.

A customer has the model's ten features, with the same ranges and categories
as the data contract (contract.py). FastAPI checks every request against
these models before any code runs, and publishes them in the OpenAPI
documentation at /docs.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from churnguard.analyst import Analysis
from churnguard.contract import AGE, CREDIT_SCORE, NUM_OF_PRODUCTS, TENURE

MAX_CUSTOMERS_PER_REQUEST = 1000

Binary = Literal[0, 1]


def _between(bounds: tuple[int, int], description: str):
    low, high = bounds
    return Field(ge=low, le=high, description=f"{description}, {low} to {high}")


class Customer(BaseModel):
    """One bank customer, as the model sees them."""

    # The field names are the columns of the data files, so a CSV row can be
    # sent as it is. A misspelt or extra field is an error, not ignored.
    model_config = ConfigDict(extra="forbid")

    CreditScore: Annotated[int, _between(CREDIT_SCORE, "Credit score")]
    Geography: Literal["France", "Germany", "Spain"]
    Gender: Literal["Female", "Male"]
    Age: Annotated[int, _between(AGE, "Age in years")]
    Tenure: Annotated[int, _between(TENURE, "Years as a customer")]
    Balance: Annotated[float, Field(ge=0, description="Account balance")]
    NumOfProducts: Annotated[int, _between(NUM_OF_PRODUCTS, "Number of bank products")]
    HasCrCard: Binary
    IsActiveMember: Binary
    EstimatedSalary: Annotated[float, Field(gt=0, description="Estimated yearly salary")]


EXAMPLE_CUSTOMER = {
    "CreditScore": 619,
    "Geography": "France",
    "Gender": "Female",
    "Age": 42,
    "Tenure": 2,
    "Balance": 0.0,
    "NumOfProducts": 1,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 101348.88,
}


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{"customers": [EXAMPLE_CUSTOMER]}]})

    customers: Annotated[list[Customer], Field(min_length=1, max_length=MAX_CUSTOMERS_PER_REQUEST)]


class Prediction(BaseModel):
    churn_probability: float = Field(description="Estimated probability that the customer leaves")
    will_churn: bool = Field(description="True if the probability is at or above the model's threshold")


class PredictionResponse(BaseModel):
    model_version: int = Field(description="Version of the champion model that answered")
    threshold: float = Field(description="Probability from which a customer is predicted to leave")
    predictions: list[Prediction] = Field(description="One per customer, in the order sent")


class Reason(BaseModel):
    feature: str
    value: str | int | float = Field(description="The customer's value of this feature, as sent")
    contribution: float = Field(
        description="SHAP value in log-odds: how much this feature moves the customer's score "
        "away from an average customer's (positive: more likely to leave)"
    )
    effect: Literal["raises", "lowers"] = Field(description="Whether it raises or lowers the risk of leaving")


class Explanation(BaseModel):
    churn_probability: float
    will_churn: bool
    reasons: list[Reason] = Field(description="The features that moved the score most, largest first")


class ExplanationResponse(BaseModel):
    model_version: int
    threshold: float
    base_score: float = Field(description="Score of an average customer, in log-odds")
    explanations: list[Explanation] = Field(description="One per customer, in the order sent")


class AnalysisResponse(BaseModel):
    model_version: int
    churn_probability: float
    will_churn: bool
    risk: Literal["high", "medium", "low"] = Field(
        description="Set from the prediction, not by the LLM: high if predicted to leave, medium from a 20% probability"
    )
    reasons: list[Reason] = Field(description="The five features that moved the score most (SHAP)")
    analysis: Analysis
    source: str = Field(description='The Claude model that wrote the analysis, or "rules" when no LLM was used')
    note: str | None = Field(description="Why the analysis was written by rules, if it was")


class ModelInfo(BaseModel):
    version: int
    threshold: float
    test_metrics: dict[str, float] = Field(description="Metrics on the test data, recorded at training time")
    trained_on: list[str] = Field(description="Source files of the training data")
    run_id: str = Field(description="MLflow run that trained it")
