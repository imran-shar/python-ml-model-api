"""Tests for the Day 39 ML Model API. Run: python3 -m unittest discover"""

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import model_api
from model_api import InputError

LOYAL = {"tenure_months": 36, "monthly_spend_pkr": 15000,
         "support_tickets": 0, "days_since_login": 1, "plan_tier": 2}
AT_RISK = {"tenure_months": 2, "monthly_spend_pkr": 0,
           "support_tickets": 6, "days_since_login": 90, "plan_tier": 0}


class TestDataAndTraining(unittest.TestCase):
    def test_dataset_is_deterministic(self):
        self.assertEqual(model_api.generate_dataset(50, seed=1),
                         model_api.generate_dataset(50, seed=1))

    def test_dataset_has_both_classes(self):
        labels = {r["churned"] for r in model_api.generate_dataset()}
        self.assertEqual(labels, {0, 1})

    def test_split_sizes_and_no_overlap_loss(self):
        data = model_api.generate_dataset(400)
        train, test = model_api.split_dataset(data)
        self.assertEqual((len(train), len(test)), (300, 100))

    def test_training_is_deterministic(self):
        train, _ = model_api.split_dataset(model_api.generate_dataset())
        self.assertEqual(model_api.train_model(train)["weights"],
                         model_api.train_model(train)["weights"])

    def test_empty_training_rows_rejected(self):
        with self.assertRaises(ValueError):
            model_api.train_model([])

    def test_held_out_metrics_beat_chance(self):
        metrics = model_api.build_model()["metrics"]
        self.assertGreater(metrics["accuracy"], 0.75)
        self.assertGreater(metrics["auc"], 0.80)
        # F1-chosen threshold: catches most churners instead of hiding
        # behind accuracy by predicting "no" for almost everyone.
        self.assertGreater(metrics["recall"], 0.70)
        self.assertEqual(metrics["rows"], 150)

    def test_learned_weight_signs_match_the_rule(self):
        model = model_api.build_model()
        weights = dict(zip(model["features"], model["weights"]))
        self.assertLess(weights["tenure_months"], 0)
        self.assertGreater(weights["support_tickets"], 0)
        self.assertGreater(weights["days_since_login"], 0)
        self.assertLess(weights["plan_tier"], 0)

    def test_sigmoid_extremes_do_not_overflow(self):
        self.assertAlmostEqual(model_api.sigmoid(1000), 1.0)
        self.assertAlmostEqual(model_api.sigmoid(-1000), 0.0)
        self.assertAlmostEqual(model_api.sigmoid(0), 0.5)


class TestModelFile(unittest.TestCase):
    def test_save_load_roundtrip_preserves_predictions(self):
        model = model_api.build_model()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            model_api.save_model(model, path)
            loaded = model_api.load_model(path)
        self.assertEqual(model_api.predict(model, LOYAL),
                         model_api.predict(loaded, LOYAL))

    def test_model_file_is_plain_json_not_pickle(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            model_api.save_model(model_api.build_model(), path)
            parsed = json.loads(path.read_text(encoding="utf-8"))
        self.assertIn("weights", parsed)
        self.assertIn("metrics", parsed)

    def test_load_rejects_missing_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            path.write_text(json.dumps({"weights": []}), encoding="utf-8")
            with self.assertRaises(ValueError):
                model_api.load_model(path)

    def test_load_rejects_feature_mismatch(self):
        model = model_api.build_model()
        model["features"] = ["something_else"] * 5
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            model_api.save_model(model, path)
            with self.assertRaises(ValueError):
                model_api.load_model(path)


class TestValidationAndPredict(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = model_api.build_model()

    def test_loyal_customer_is_low_risk(self):
        result = model_api.predict(self.model, LOYAL)
        self.assertLess(result["churn_probability"], 0.2)
        self.assertEqual(result["risk_band"], "low")
        self.assertFalse(result["churn_predicted"])

    def test_at_risk_customer_is_high_risk(self):
        result = model_api.predict(self.model, AT_RISK)
        self.assertGreater(result["churn_probability"], 0.8)
        self.assertEqual(result["risk_band"], "high")
        self.assertTrue(result["churn_predicted"])

    def test_prediction_carries_model_version(self):
        result = model_api.predict(self.model, LOYAL)
        self.assertEqual(result["model_version"], model_api.MODEL_VERSION)

    def test_missing_field_names_the_field(self):
        payload = dict(LOYAL)
        del payload["tenure_months"]
        with self.assertRaisesRegex(InputError, "tenure_months"):
            model_api.predict(self.model, payload)

    def test_unknown_field_rejected(self):
        with self.assertRaisesRegex(InputError, "unknown field: nickname"):
            model_api.predict(self.model, {**LOYAL, "nickname": "ali"})

    def test_string_value_rejected(self):
        with self.assertRaisesRegex(InputError, "support_tickets"):
            model_api.predict(self.model, {**LOYAL, "support_tickets": "many"})

    def test_bool_is_not_a_number(self):
        with self.assertRaisesRegex(InputError, "plan_tier"):
            model_api.predict(self.model, {**LOYAL, "plan_tier": True})

    def test_out_of_range_names_field_and_bounds(self):
        with self.assertRaisesRegex(InputError, "days_since_login.*0 and 365"):
            model_api.predict(self.model, {**LOYAL, "days_since_login": 900})

    def test_negative_tenure_rejected(self):
        with self.assertRaises(InputError):
            model_api.predict(self.model, {**LOYAL, "tenure_months": -1})

    def test_non_object_payload_rejected(self):
        with self.assertRaises(InputError):
            model_api.predict(self.model, [1, 2, 3])

    def test_more_tickets_means_more_risk(self):
        calm = model_api.predict(self.model, {**AT_RISK, "support_tickets": 0})
        angry = model_api.predict(self.model, {**AT_RISK, "support_tickets": 12})
        self.assertGreater(angry["churn_probability"],
                           calm["churn_probability"])


class TestHttpApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(
            ("127.0.0.1", 0), model_api.make_handler(model_api.build_model()))
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever,
                                      daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def _request(self, method, path, body=None):
        raw = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", data=raw, method=method,
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_health(self):
        status, body = self._request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "ok")

    def test_model_card_exposes_features_and_metrics(self):
        status, body = self._request("GET", "/model")
        self.assertEqual(status, 200)
        self.assertIn("tenure_months", body["features"])
        self.assertIn("accuracy", body["metrics"])

    def test_predict_round_trip(self):
        status, body = self._request("POST", "/predict", AT_RISK)
        self.assertEqual(status, 200)
        self.assertTrue(body["churn_predicted"])

    def test_predict_bad_input_is_400_with_reason(self):
        status, body = self._request("POST", "/predict", {"tenure_months": 3})
        self.assertEqual(status, 400)
        self.assertIn("missing field", body["error"])

    def test_batch_predict(self):
        status, body = self._request(
            "POST", "/predict/batch", {"customers": [LOYAL, AT_RISK]})
        self.assertEqual(status, 200)
        self.assertEqual(len(body["predictions"]), 2)
        self.assertLess(body["predictions"][0]["churn_probability"],
                        body["predictions"][1]["churn_probability"])

    def test_batch_error_names_the_index(self):
        status, body = self._request(
            "POST", "/predict/batch",
            {"customers": [LOYAL, {**AT_RISK, "plan_tier": 9}]})
        self.assertEqual(status, 400)
        self.assertIn("customers[1]", body["error"])

    def test_batch_cap_enforced(self):
        status, body = self._request(
            "POST", "/predict/batch",
            {"customers": [LOYAL] * (model_api.MAX_BATCH + 1)})
        self.assertEqual(status, 400)
        self.assertIn("capped", body["error"])

    def test_unknown_route_is_404(self):
        status, _ = self._request("GET", "/nope")
        self.assertEqual(status, 404)


class TestDockerfile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dockerfile = (Path(__file__).parent / "Dockerfile").read_text(
            encoding="utf-8")

    def test_uses_slim_python_base(self):
        self.assertIn("FROM python:3.12-slim", self.dockerfile)

    def test_runs_as_non_root(self):
        self.assertIn("USER appuser", self.dockerfile)

    def test_copies_model_and_code_only(self):
        self.assertIn("COPY model_api.py model.json", self.dockerfile)

    def test_healthcheck_hits_health_route(self):
        self.assertIn("HEALTHCHECK", self.dockerfile)
        self.assertIn("/health", self.dockerfile)

    def test_no_pip_install_needed(self):
        instructions = [line for line in self.dockerfile.splitlines()
                        if line.strip() and not line.strip().startswith("#")]
        self.assertFalse(any("pip install" in line for line in instructions))


if __name__ == "__main__":
    unittest.main()
