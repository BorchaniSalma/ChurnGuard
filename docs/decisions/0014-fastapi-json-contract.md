# 0014. Serve predictions with FastAPI, from JSON validated against the data contract

**Status:** accepted (step 5)

## Context

The Flask API from the Udacity project predicted from a CSV file on the
server, named in the request (`{"file_name": "data/test/testdata.csv"}`). A
caller had to put a file on the server first, any readable path could be
requested, and nothing checked the data before it reached the model: an
unknown country silently became the code -1.

## Decision

Replace Flask with FastAPI:

- `POST /predict` takes `{"customers": [...]}`, 1 to 1,000 customers, each with
  the ten model features under the column names of the data files.
- A pydantic model (`schemas.Customer`) checks each customer with **the same
  ranges and categories as the Pandera data contract**: they are constants in
  `contract.py` used by both, and a test fails if the two disagree on the
  fields. A misspelt or extra field is an error. The answer to a bad request is
  a 422 that names every bad field.
- The answer gives each customer's probability and decision, the threshold and
  the version of the model that answered, so a prediction can be traced back
  to its model in the registry.
- `/health` (the process is up) and `/ready` (a champion is loaded) are
  separate, as container platforms expect: a pod without a model stays out of
  the load balancer instead of being restarted forever.
- The OpenAPI documentation at `/docs` is generated from the same models, with
  an example customer.

## Alternatives

- **Keep Flask and validate by hand:** the validation, error messages and
  documentation that FastAPI derives from the pydantic models would all be
  written and kept in sync by hand.
- **Validate requests with the Pandera schema:** one schema instead of two
  sets of constants, but Pandera answers with a DataFrame of failures, not
  field-level JSON errors, and it does not produce OpenAPI documentation.
- **BentoML, MLflow's `mlflow models serve`, or a model server (Seldon,
  KServe):** they serve a model well, but the API here also reads the
  registry's alias, the drift profile and the data contract. A small FastAPI
  app keeps that logic in this repository and in Python.

## Consequences

- The old `/prediction` and `/scoring` endpoints are gone (`/model` replaces
  `/scoring`); `churnguard api-report` uses the new ones.
- Flask and gunicorn are no longer ChurnGuard dependencies (MLflow's own UI
  still installs them). The HTTP client is httpx2, which Starlette's test
  client now expects; `requests` is gone.
- The endpoints are synchronous functions: FastAPI runs them in a thread pool,
  so a prediction does not block other requests. The champion cache has a lock,
  so a newly promoted model is loaded once.
- There is no authentication or rate limit: the API is meant to run behind a
  gateway that provides them.
