# ML Model API + Dockerfile — Day 39

Train a customer churn-risk model, save it as readable JSON, and serve
predictions over HTTP — the deployment step that turns a notebook model
into something a client's app can actually call.

**Standard library only.** No Flask, no scikit-learn, no pickle, no API
key. Logistic regression, feature scaling, threshold tuning, the HTTP
server, and the metrics are all written from scratch.

## The pipeline

1. **Train** — 600 synthetic customers from a known churn rule, split
   450 train / 150 held-out. Features are standardised (mean/std saved
   with the model), logistic regression is fit by gradient descent.
2. **Threshold tuning** — the default 0.5 cutoff hides behind accuracy
   when churners are the minority (recall was 24%). The threshold is
   chosen to maximise F1 on the *training* rows, then metrics are
   reported on held-out rows that choice never saw.
3. **Save as JSON, not pickle** — `model.json` holds the version,
   features, scaling, weights, threshold, and held-out metrics in plain
   text. Anyone can audit exactly what shipped; loading it can never
   execute code the way unpickling can.
4. **Serve** — `GET /health`, `GET /model` (the model card: feature
   contract + metrics), `POST /predict`, `POST /predict/batch`
   (capped at 100). Bad input gets a 400 naming the exact field —
   missing, unknown, non-numeric, boolean, or out of range.

## Run it

```bash
python3 model_api.py --demo      # train in memory, score 2 customers
python3 model_api.py --train     # write model.json
python3 model_api.py --serve     # API on http://127.0.0.1:8000
python3 model_api.py --predict '{"tenure_months":2,"monthly_spend_pkr":0,"support_tickets":6,"days_since_login":90,"plan_tier":0}'
python3 -m unittest discover     # 36 tests
```

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"tenure_months":36,"monthly_spend_pkr":15000,"support_tickets":0,"days_since_login":1,"plan_tier":2}'
# {"churn_probability": 0.0096, "churn_predicted": false,
#  "risk_band": "low", "model_version": "churn-logreg-1.0.0"}
```

## Docker

```bash
docker build -t churn-model-api .
docker run -p 8000:8000 churn-model-api
curl localhost:8000/health
```

The image is `python:3.12-slim` with only `model_api.py` + `model.json`
copied in — no `pip install` step at all, because there are no
dependencies. It runs as a non-root user and carries a `HEALTHCHECK`
that hits `/health` using Python itself (the slim image has no curl).

## Demo result

```
Trained churn-logreg-1.0.0 on 450 rows (synthetic data, known rule).
Held-out 150 rows: accuracy 79.3%, precision 51.8%, recall 84.9%, AUC 0.818
  loyal pro user: churn 1.0% (low risk)
  quiet free user: churn 97.8% (high risk)
```

Precision is the honest trade: catching 85% of churners means about
half the flagged customers would have stayed anyway. For a retention
offer that is usually the right trade; the threshold in `model.json`
is where you would change your mind.

## Honest limitations

- **The data is synthetic**, generated from a known rule. The metrics
  prove the train → save → serve → validate pipeline works; they say
  nothing about real customers. Swap `generate_dataset()` for real
  rows and everything downstream stays the same.
- **Linear model.** Logistic regression cannot learn interactions
  (e.g. "tickets only matter for free users") unless you add them as
  features. It is the right first deployment, not the final model.
- **No auth, rate limiting, or HTTPS** in the server itself — put it
  behind a gateway/reverse proxy before exposing it publicly.
- The Dockerfile follows standard practice (slim base, non-root,
  healthcheck, `.dockerignore`) but building it needs Docker on your
  machine; the API it packages is fully tested without Docker.
