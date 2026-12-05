# автор: Ильяков Максим, МО25-1м

import sqlite3
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from service import app as flask_app
from service import predict as prediction_models


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """Тестовый клиент Flask с изолированной SQLite-базой и тестовой моделью."""
    test_db = str(tmp_path / "test_predictions.db")
    monkeypatch.setattr(flask_app, "DB_PATH", test_db)
    monkeypatch.setitem(flask_app.tokens, "test-ci-token", "ci_user")
    flask_app.init_db()

    # подменяем предиктор на мини-модель Ridge, обученную на 7 фичах
    X_dummy = pd.DataFrame(
        [
            [35.0, 9, 1, 0, 0, True, False],
            [54.0, 12, 0, 1, 0, False, False],
            [78.0, 17, 0, 0, 1, False, True],
            [42.0, 5, 1, 0, 0, False, True],
        ],
        columns=prediction_models.FEATURES,
    )
    y_dummy = np.array([9_500_000, 14_200_000, 21_000_000, 11_000_000])

    reg = Ridge(alpha=1.0).fit(X_dummy, y_dummy)

    def test_predictor(X):
        df = pd.DataFrame(X, columns=prediction_models.FEATURES)
        return reg.predict(df)

    monkeypatch.setitem(flask_app.app.config, "predictor", test_predictor)
    monkeypatch.setitem(flask_app.app.config, "model_name", "ci_ridge_model")
    monkeypatch.setitem(flask_app.app.config, "TESTING", True)

    with flask_app.app.test_client() as test_client:
        yield test_client


def test_baseline_predictor_contract():
    """Проверка контракта базового предиктора: принимает матрицу X, возвращает список цен."""
    predictor = prediction_models.get_predictor("baseline_const")
    sample_X = [
        [50.1, 9, 0, 0, 1, False, False],
        [88.0, 21, 0, 0, 1, False, True],
    ]
    preds = predictor(sample_X)
    assert len(preds) == 2
    assert all(p > 0 and np.isfinite(p) for p in preds)


def test_api_predict_and_sqlite_logging(client):
    """Проверка POST /api/numbers, авторизации, записи в SQLite и /dashboard."""
    payload = {"area": 56.0, "total_floors": 9, "rooms": 2, "floor": 5}

    # проверяем запрос без токена
    resp_unauth = client.post("/api/numbers", json=payload)
    assert resp_unauth.status_code == 401

    # проверяем прогноз с валидным токеном
    resp = client.post(
        "/api/numbers",
        json=payload,
        headers={"Authorization": "Bearer test-ci-token"},
    )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "success"
    assert isinstance(body["data"], int)
    assert 1_000_000 < body["data"] < 100_000_000

    # проверяем журнал SQLite и дашборд
    records, stats = flask_app.get_dashboard_data(limit=10)
    assert stats["total"] == 1
    assert stats["ok_count"] == 1
    first_record = next(iter(records))
    assert first_record["raw_input"]["area"] == 56.0
    assert first_record["http_status"] == 200
    assert first_record["latency_ms"] >= 0

    dash_resp = client.get("/dashboard")
    assert dash_resp.status_code == 200
    assert "ci_ridge_model" in dash_resp.get_data(as_text=True)


def test_monitoring_records_model_unavailability_and_invalid_json(client, monkeypatch):
    def unavailable(model_name):
        raise RuntimeError("registry unavailable")

    monkeypatch.setitem(flask_app.app.config, "predictor", None)
    monkeypatch.setattr(prediction_models, "get_predictor", unavailable)
    headers = {"Authorization": "Bearer test-ci-token"}
    bad_json = client.post("/api/numbers", data="{", content_type="application/json", headers=headers)
    unavailable_model = client.post(
        "/api/numbers", json={"area": 56, "total_floors": 9, "rooms": 2, "floor": 5}, headers=headers
    )

    assert bad_json.status_code == 400
    assert unavailable_model.status_code == 503
    records, stats = flask_app.get_dashboard_data()
    assert [row["http_status"] for row in records] == [503, 400]
    assert stats["error_count"] == 2
    assert stats["server_error_pct"] == 50
    assert stats["p95_ms"] >= 0
    assert "p95" in client.get("/dashboard").get_data(as_text=True)


def test_existing_sqlite_log_is_migrated(tmp_path, monkeypatch):
    path = tmp_path / "existing.db"
    with sqlite3.connect(path) as conn:
        conn.executescript("""
            CREATE TABLE prediction_logs (
                id INTEGER PRIMARY KEY, timestamp TEXT NOT NULL, model TEXT NOT NULL,
                status TEXT NOT NULL, raw_input TEXT NOT NULL, features TEXT, prediction INTEGER, error TEXT
            );
            INSERT INTO prediction_logs
            VALUES (1, '2026-12-01', 'old', 'success', '{}', NULL, 10000000, NULL);
        """)
    conn.close()
    monkeypatch.setattr(flask_app, "DB_PATH", str(path))

    flask_app.init_db()
    flask_app.init_db()
    records, stats = flask_app.get_dashboard_data()

    assert records[0]["prediction"] == 10000000
    assert records[0]["latency_ms"] is None
    assert stats["p95_ms"] is None
    assert stats["server_error_pct"] is None
