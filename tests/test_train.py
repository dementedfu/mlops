# автор: Ильяков Максим, МО25-1м

import hashlib

import mlflow
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

import train
from service import app as prediction_service
from service import predict


def write_raw_features(path, constant_price=False):
    pd.DataFrame([
        {
            "id": index,
            "area": 30 + index,
            "rooms": index % 4,
            "floor": 1 if index % 2 else 9,
            "total_floors": 9,
            "price": 5_000_000 if constant_price else 1_000_000 + 100_000 * (30 + index),
        }
        for index in range(1, 101)
    ]).to_csv(path, index=False)


def test_load_data_accepts_sem02_output(tmp_path):
    raw = tmp_path / "raw_features.csv"
    write_raw_features(raw)
    with raw.open("a", encoding="utf-8") as file:
        file.write("101,45,2,10,9,5000000\n")

    features = train.load_data(raw)

    assert features.columns.tolist() == train.FEATURE_COLS + ["price"]
    assert len(features) == 100
    assert features.iloc[0].to_dict() == {
        "total_meters": 31.0, "floors_count": 9, "rooms_1": 1, "rooms_2": 0,
        "rooms_3": 0, "first_floor": True, "last_floor": False, "price": 4_100_000,
    }


def test_mlflow_records_baseline_and_only_promotes_better_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "__file__", str(tmp_path / "train.py"))
    previous_uri = mlflow.get_tracking_uri()
    uri = f"sqlite:///{(tmp_path / 'tracking.db').as_posix()}"
    raw = tmp_path / train.RAW_DATA_PATH
    raw.parent.mkdir()
    write_raw_features(raw)
    output_hash = hashlib.md5(raw.read_bytes(), usedforsecurity=False).hexdigest()
    (tmp_path / "dvc.lock").write_text(
        "stages:\n  preprocess:\n    deps:\n    - path: data\n      md5: test.dir\n"
        f"    outs:\n    - path: {train.RAW_DATA_PATH}\n      md5: {output_hash}\n",
        encoding="utf-8",
    )
    try:
        train.train(data_path=raw, tracking_uri=uri)
        client = MlflowClient(tracking_uri=uri)
        experiment = client.get_experiment_by_name(train.EXPERIMENT_NAME)
        (winner,) = client.search_runs([experiment.experiment_id])
        champion = client.get_model_version_by_alias(train.REGISTERED_MODEL_NAME, train.CHAMPION_TAG)

        assert winner.data.metrics["test_mae"] < winner.data.metrics["baseline_test_mae"]
        assert len(winner.data.params["input_sha256"]) == 64
        assert winner.data.params["dvc_data_md5"] == "test.dir"
        assert client.list_artifacts(winner.info.run_id, "predictions")
        loaded = mlflow.pyfunc.load_model(f"models:/{train.REGISTERED_MODEL_NAME}@{train.CHAMPION_TAG}")
        assert len(loaded.predict(train.load_data(raw)[train.FEATURE_COLS].head(1))) == 1

        monkeypatch.setattr(predict, "MLFLOW_TRACKING_URI", uri)
        monkeypatch.setattr(predict, "MLFLOW_MODEL_NAME", train.REGISTERED_MODEL_NAME)
        monkeypatch.setattr(prediction_service, "DB_PATH", str(tmp_path / "predictions.db"))
        monkeypatch.setitem(prediction_service.app.config, "model_name", "mlflow_champion")
        monkeypatch.setitem(prediction_service.app.config, "predictor", None)
        monkeypatch.setitem(prediction_service.tokens, "test-ci-token", "ci_user")
        prediction_service.init_db()
        with prediction_service.app.test_client() as api:
            response = api.post(
                "/api/numbers",
                json={"area": 52, "rooms": 2, "floor": 3, "total_floors": 9},
                headers={"Authorization": "Bearer test-ci-token"},
            )
        assert response.status_code == 200
        assert response.json["data"] > 0
        (logged,), _ = prediction_service.get_dashboard_data()
        assert logged["model_version"] == str(champion.version)

        write_raw_features(raw, constant_price=True)
        train.train(data_path=raw, tracking_uri=uri)
        runs = client.search_runs([experiment.experiment_id])
        assert len(runs) == 2
        (other,) = [run for run in runs if run.info.run_id != winner.info.run_id]
        assert other.data.metrics["baseline_test_mae"] == pytest.approx(0.0)
        assert "dvc_data_md5" not in other.data.params
        assert client.get_model_version_by_alias(train.REGISTERED_MODEL_NAME, train.CHAMPION_TAG).version == (
            champion.version
        )
    finally:
        mlflow.set_tracking_uri(previous_uri)
