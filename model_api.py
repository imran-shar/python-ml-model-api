#!/usr/bin/env python3
"""ML Model API + Dockerfile - Day 39.

Train a small churn-risk model from scratch, save it as plain JSON, and
serve predictions over HTTP. Standard library only: no Flask, no
scikit-learn, no pickle. The model file is human-readable on purpose -
anyone can open model.json and see the weights, the feature scaling,
the threshold, and the held-out metrics that shipped with it.

The training data is synthetic and generated from a known rule, so the
metrics prove the pipeline works end to end; they say nothing about
real customers. Swap generate_dataset() for real rows and the rest of
the file (train -> save -> serve -> validate) stays the same.
"""

import argparse
import json
import math
import random
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MODEL_VERSION = "churn-logreg-1.0.0"
DEFAULT_MODEL_PATH = Path(__file__).with_name("model.json")
MAX_BATCH = 100
MAX_BODY_BYTES = 64 * 1024

# name -> (minimum, maximum) accepted at prediction time. Ranges are a
# contract: a value outside them is a caller bug, not a prediction.
FEATURES = {
    "tenure_months": (0, 120),
    "monthly_spend_pkr": (0, 1_000_000),
    "support_tickets": (0, 50),
    "days_since_login": (0, 365),
    "plan_tier": (0, 2),  # 0 = free, 1 = basic, 2 = pro
}
FEATURE_NAMES = list(FEATURES)


class InputError(ValueError):
    """A prediction payload the caller must fix; message names the field."""


# ---------------------------------------------------------------- data

def generate_dataset(rows=600, seed=42):
    """Synthetic customers with a known churn rule, so tests can verify
    the model actually learns the signal instead of memorising noise."""
    rng = random.Random(seed)
    data = []
    for _ in range(rows):
        tenure = rng.randint(0, 60)
        spend = round(rng.uniform(0, 20000), 2)
        tickets = min(20, int(rng.expovariate(1 / 2.5)))
        idle = min(180, int(rng.expovariate(1 / 25)))
        tier = rng.choices([0, 1, 2], weights=[5, 3, 2])[0]
        logit = (
            -0.9
            - 0.045 * tenure
            - 0.00006 * spend
            + 0.38 * tickets
            + 0.028 * idle
            - 0.55 * tier
        )
        churned = 1 if rng.random() < sigmoid(logit) else 0
        data.append(
            {
                "tenure_months": tenure,
                "monthly_spend_pkr": spend,
                "support_tickets": tickets,
                "days_since_login": idle,
                "plan_tier": tier,
                "churned": churned,
            }
        )
    return data


def split_dataset(data, test_fraction=0.25, seed=7):
    shuffled = list(data)
    random.Random(seed).shuffle(shuffled)
    cut = int(len(shuffled) * (1 - test_fraction))
    return shuffled[:cut], shuffled[cut:]


# ---------------------------------------------------------------- model

def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def _vector(row):
    return [float(row[name]) for name in FEATURE_NAMES]


def train_model(train_rows, epochs=600, learning_rate=0.15, l2=0.001):
    """Logistic regression by batch gradient descent on standardised
    features. Deterministic: same rows in, same weights out."""
    if not train_rows:
        raise ValueError("cannot train on zero rows")
    matrix = [_vector(r) for r in train_rows]
    labels = [int(r["churned"]) for r in train_rows]
    means, stds = [], []
    for col in range(len(FEATURE_NAMES)):
        values = [row[col] for row in matrix]
        mean = sum(values) / len(values)
        variance = sum((v - mean) ** 2 for v in values) / len(values)
        means.append(mean)
        stds.append(math.sqrt(variance) or 1.0)  # constant column guard
    scaled = [
        [(row[c] - means[c]) / stds[c] for c in range(len(FEATURE_NAMES))]
        for row in matrix
    ]
    weights = [0.0] * len(FEATURE_NAMES)
    bias = 0.0
    n = len(scaled)
    for _ in range(epochs):
        grad_w = [0.0] * len(weights)
        grad_b = 0.0
        for row, label in zip(scaled, labels):
            error = sigmoid(bias + sum(w * x for w, x in zip(weights, row))) - label
            for c in range(len(weights)):
                grad_w[c] += error * row[c]
            grad_b += error
        for c in range(len(weights)):
            weights[c] -= learning_rate * (grad_w[c] / n + l2 * weights[c])
        bias -= learning_rate * grad_b / n
    model = {
        "model_version": MODEL_VERSION,
        "features": FEATURE_NAMES,
        "means": means,
        "stds": stds,
        "weights": weights,
        "bias": bias,
        "threshold": 0.5,
        "trained_rows": n,
    }
    # A default 0.5 threshold is rarely right when churners are the
    # minority: it stays accurate by mostly saying "no". Pick the
    # threshold that maximises F1 on the TRAINING rows, then report
    # metrics on held-out rows the choice never saw.
    model["threshold"] = choose_threshold(model, train_rows)
    return model


def choose_threshold(model, rows):
    scored = [(predict_probability(model, r), int(r["churned"])) for r in rows]
    best_threshold, best_f1 = 0.5, -1.0
    for step in range(5, 96, 5):
        threshold = step / 100
        tp = sum(1 for p, y in scored if p >= threshold and y == 1)
        fp = sum(1 for p, y in scored if p >= threshold and y == 0)
        fn = sum(1 for p, y in scored if p < threshold and y == 1)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        if f1 > best_f1:
            best_threshold, best_f1 = threshold, f1
    return best_threshold


def evaluate(model, rows):
    """Accuracy / precision / recall / AUC on rows the model never saw
    in training (the caller passes the held-out split)."""
    if not rows:
        raise ValueError("cannot evaluate on zero rows")
    scored = [(predict_probability(model, r), int(r["churned"])) for r in rows]
    tp = sum(1 for p, y in scored if p >= model["threshold"] and y == 1)
    fp = sum(1 for p, y in scored if p >= model["threshold"] and y == 0)
    fn = sum(1 for p, y in scored if p < model["threshold"] and y == 1)
    tn = sum(1 for p, y in scored if p < model["threshold"] and y == 0)
    positives = [p for p, y in scored if y == 1]
    negatives = [p for p, y in scored if y == 0]
    if positives and negatives:
        wins = sum(
            1.0 if pos > neg else 0.5 if pos == neg else 0.0
            for pos in positives
            for neg in negatives
        )
        auc = wins / (len(positives) * len(negatives))
    else:
        auc = 0.5
    return {
        "rows": len(rows),
        "accuracy": round((tp + tn) / len(rows), 4),
        "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
        "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
        "auc": round(auc, 4),
    }


def build_model(rows=600, seed=42):
    """Full pipeline: generate -> split -> train -> evaluate -> package."""
    train_rows, test_rows = split_dataset(generate_dataset(rows, seed))
    model = train_model(train_rows)
    model["metrics"] = evaluate(model, test_rows)
    model["data_note"] = (
        "Synthetic data from a known rule; metrics verify the pipeline, "
        "not real-world churn."
    )
    return model


def save_model(model, path=DEFAULT_MODEL_PATH):
    Path(path).write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    return Path(path)


def load_model(path=DEFAULT_MODEL_PATH):
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {"model_version", "features", "means", "stds", "weights",
                "bias", "threshold"}
    missing = required - model.keys()
    if missing:
        raise ValueError(f"model file missing keys: {sorted(missing)}")
    if model["features"] != FEATURE_NAMES:
        raise ValueError("model features do not match this code's contract")
    lengths = {len(model[k]) for k in ("means", "stds", "weights")}
    if lengths != {len(FEATURE_NAMES)}:
        raise ValueError("model means/stds/weights lengths do not match features")
    return model


# ---------------------------------------------------------------- predict

def validate_payload(payload):
    if not isinstance(payload, dict):
        raise InputError("payload must be a JSON object of feature values")
    for name in FEATURE_NAMES:
        if name not in payload:
            raise InputError(f"missing field: {name}")
    extra = sorted(set(payload) - set(FEATURE_NAMES))
    if extra:
        raise InputError(f"unknown field: {extra[0]}")
    clean = {}
    for name, (low, high) in FEATURES.items():
        value = payload[name]
        # bool is a subclass of int in Python; True is not a tenure.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InputError(f"{name} must be a number")
        if not math.isfinite(value):
            raise InputError(f"{name} must be a finite number")
        if value < low or value > high:
            raise InputError(f"{name} must be between {low} and {high}")
        clean[name] = float(value)
    return clean


def predict_probability(model, features):
    z = model["bias"]
    for i, name in enumerate(FEATURE_NAMES):
        scaled = (float(features[name]) - model["means"][i]) / model["stds"][i]
        z += model["weights"][i] * scaled
    return sigmoid(z)


def predict(model, payload):
    clean = validate_payload(payload)
    probability = predict_probability(model, clean)
    label = 1 if probability >= model["threshold"] else 0
    band = "high" if probability >= 0.7 else "medium" if probability >= 0.4 else "low"
    return {
        "churn_probability": round(probability, 4),
        "churn_predicted": bool(label),
        "risk_band": band,
        "model_version": model["model_version"],
    }


# ---------------------------------------------------------------- HTTP API

def make_handler(model):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep test/demo output clean
            pass

        def _send(self, status, body):
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY_BYTES:
                raise InputError("request body too large")
            raw = self.rfile.read(length) if length else b""
            try:
                return json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                raise InputError("request body must be valid JSON")

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"status": "ok",
                                 "model_version": model["model_version"]})
            elif self.path == "/model":
                self._send(200, {
                    "model_version": model["model_version"],
                    "features": {n: {"min": lo, "max": hi}
                                 for n, (lo, hi) in FEATURES.items()},
                    "threshold": model["threshold"],
                    "trained_rows": model.get("trained_rows"),
                    "metrics": model.get("metrics"),
                    "data_note": model.get("data_note"),
                })
            else:
                self._send(404, {"error": f"no route: GET {self.path}"})

        def do_POST(self):
            try:
                if self.path == "/predict":
                    self._send(200, predict(model, self._read_json()))
                elif self.path == "/predict/batch":
                    body = self._read_json()
                    if not isinstance(body, dict) or not isinstance(
                        body.get("customers"), list
                    ):
                        raise InputError("body must be {\"customers\": [...]}")
                    customers = body["customers"]
                    if not customers:
                        raise InputError("customers must not be empty")
                    if len(customers) > MAX_BATCH:
                        raise InputError(
                            f"customers is capped at {MAX_BATCH} per request")
                    results = []
                    for index, customer in enumerate(customers):
                        try:
                            results.append(predict(model, customer))
                        except InputError as exc:
                            raise InputError(f"customers[{index}]: {exc}")
                    self._send(200, {"predictions": results,
                                     "model_version": model["model_version"]})
                else:
                    self._send(404, {"error": f"no route: POST {self.path}"})
            except InputError as exc:
                self._send(400, {"error": str(exc)})

    return Handler


def serve(model, host="127.0.0.1", port=8000):
    server = ThreadingHTTPServer((host, port), make_handler(model))
    print(f"Serving {model['model_version']} on http://{host}:{port} "
          f"(GET /health, GET /model, POST /predict, POST /predict/batch)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


# ---------------------------------------------------------------- CLI

DEMO_CUSTOMERS = {
    "loyal pro user": {"tenure_months": 36, "monthly_spend_pkr": 15000,
                       "support_tickets": 0, "days_since_login": 1,
                       "plan_tier": 2},
    "quiet free user": {"tenure_months": 2, "monthly_spend_pkr": 0,
                        "support_tickets": 6, "days_since_login": 90,
                        "plan_tier": 0},
}


def run_demo():
    model = build_model()
    print(f"Trained {model['model_version']} on {model['trained_rows']} rows "
          f"(synthetic data, known rule).")
    m = model["metrics"]
    print(f"Held-out {m['rows']} rows: accuracy {m['accuracy']:.1%}, "
          f"precision {m['precision']:.1%}, recall {m['recall']:.1%}, "
          f"AUC {m['auc']:.3f}")
    for name, customer in DEMO_CUSTOMERS.items():
        result = predict(model, customer)
        print(f"  {name}: churn {result['churn_probability']:.1%} "
              f"({result['risk_band']} risk)")
    return model


def main(argv=None):
    parser = argparse.ArgumentParser(description="ML Model API - Day 39")
    parser.add_argument("--train", action="store_true",
                        help="train and write model.json")
    parser.add_argument("--demo", action="store_true",
                        help="train in memory and score two demo customers")
    parser.add_argument("--serve", action="store_true", help="serve the API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--predict", metavar="JSON",
                        help="score one customer given as a JSON object")
    args = parser.parse_args(argv)
    try:
        if args.demo:
            run_demo()
        elif args.train:
            model = build_model()
            path = save_model(model)
            print(f"Wrote {path} ({model['model_version']}, "
                  f"held-out accuracy {model['metrics']['accuracy']:.1%})")
        elif args.predict:
            model = load_model() if DEFAULT_MODEL_PATH.exists() else build_model()
            print(json.dumps(predict(model, json.loads(args.predict)), indent=2))
        elif args.serve:
            model = load_model() if DEFAULT_MODEL_PATH.exists() else build_model()
            serve(model, args.host, args.port)
        else:
            parser.print_help()
    except (InputError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
