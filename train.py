# автор: Ильяков Максим, МО25-1м

"""Обучение регрессии с трекингом экспериментов в MLflow."""

import argparse
import hashlib
import os
import tempfile
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from yaml import safe_load


DATA_PATH = "features/train_features.csv"
RAW_DATA_PATH = "features/raw_features.csv"
TARGET_COL = "price"
RAW_COLS = ["area", "rooms", "floor", "total_floors", TARGET_COL]

# порядок признаков совпадает с service/predict.py
FEATURE_COLS = [
    "total_meters",
    "floors_count",
    "rooms_1",
    "rooms_2",
    "rooms_3",
    "first_floor",
    "last_floor",
]

PARAMS = {
    "model": "ridge",          # варианты: linear или ridge
    "alpha": 100,              # только для ridge
    "test_size": 0.2,
    "random_state": 42,
    "log_target": True,        # обучать на log1p(price), предсказывать в рублях
}

EXPERIMENT_NAME = "domclick_price_regression"
REGISTERED_MODEL_NAME = "LinReg"
CHAMPION_TAG = "champion"
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")


def load_data(path: str | Path) -> pd.DataFrame:
    source = pd.read_csv(path)
    required = FEATURE_COLS + [TARGET_COL]
    if set(required).issubset(source.columns):
        df = source[required].copy()
        for column in ("first_floor", "last_floor"):
            df[column] = df[column].replace({"True": 1, "False": 0, "true": 1, "false": 0})
        df = df.apply(pd.to_numeric, errors="coerce")
        df = df[df[["first_floor", "last_floor"]].isin([0, 1]).all(axis=1)]
    elif set(RAW_COLS).issubset(source.columns):
        raw = source[RAW_COLS].apply(pd.to_numeric, errors="coerce")
        raw = raw[np.isfinite(raw).all(axis=1) & (raw[TARGET_COL] > 0) & (raw["area"] > 0)]
        integer_columns = ["rooms", "floor", "total_floors"]
        raw = raw[
            (raw[integer_columns] % 1 == 0).all(axis=1)
            & (raw["rooms"] >= 0)
            & (raw["floor"] >= 1)
            & (raw["floor"] <= raw["total_floors"])
        ]
        if "id" in source:
            ids = source.loc[raw.index, "id"]
            raw = raw[ids.isna() | ~ids.duplicated()]
        df = pd.DataFrame({
            "total_meters": raw["area"],
            "floors_count": raw["total_floors"],
            "rooms_1": raw["rooms"] == 1,
            "rooms_2": raw["rooms"] == 2,
            "rooms_3": raw["rooms"] == 3,
            "first_floor": raw["floor"] == 1,
            "last_floor": raw["floor"] == raw["total_floors"],
            TARGET_COL: raw[TARGET_COL],
        })
    else:
        raise ValueError("CSV должен содержать сырые поля объявлений или подготовленные признаки и price.")

    df = df[np.isfinite(df).all(axis=1) & (df[TARGET_COL] > 0) & (df["total_meters"] > 0)]
    df = df[(df["floors_count"] >= 1) & (df["floors_count"] % 1 == 0)]
    print(f"После проверки: {len(df)} строк из {len(source)}")
    if len(df) < 50:
        raise ValueError("Слишком мало данных для обучения (<50 строк).")

    return df.astype({
        "total_meters": "float64", "floors_count": "int64", "rooms_1": "int64", "rooms_2": "int64",
        "rooms_3": "int64", "first_floor": bool, "last_floor": bool, TARGET_COL: "float64",
    })


def build_model(params: dict):
    if params["model"] == "ridge":
        reg = Ridge(alpha=params["alpha"], random_state=params["random_state"])
    else:
        reg = LinearRegression()

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", reg),
    ])

    if params["log_target"]:
        return TransformedTargetRegressor(
            regressor=pipe,
            func=np.log1p,
            inverse_func=np.expm1,
        )
    return pipe


def evaluate(y_true, y_pred) -> dict:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "mape_pct": float(mean_absolute_percentage_error(y_true, y_pred) * 100),
    }


def data_provenance(data_path: Path) -> dict:
    with data_path.open("rb") as source:
        metadata = {"input_sha256": hashlib.file_digest(source, "sha256").hexdigest()}

    root = Path(__file__).resolve().parent
    lock_path = root / "dvc.lock"
    if not lock_path.is_file() or data_path.resolve() != (root / RAW_DATA_PATH):
        return metadata

    stages = safe_load(lock_path.read_text(encoding="utf-8"))["stages"]
    stage = stages.get("preprocess", {})
    output = next((item for item in stage.get("outs", []) if item["path"] == RAW_DATA_PATH), {})
    dependency = next((item for item in stage.get("deps", []) if item["path"] == "data"), {})
    with data_path.open("rb") as source:
        output_md5 = hashlib.file_digest(source, lambda: hashlib.md5(usedforsecurity=False)).hexdigest()
    if output.get("md5") == output_md5 and "md5" in dependency:
        metadata["dvc_data_md5"] = dependency["md5"]
    return metadata


def train(data_path: str | Path | None = None, tracking_uri: str | None = None):
    if data_path is None:
        data_path = RAW_DATA_PATH if Path(RAW_DATA_PATH).is_file() else DATA_PATH
    data_path = Path(data_path)
    df = load_data(data_path)
    provenance = data_provenance(data_path)
    mlflow.set_tracking_uri(tracking_uri or MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=PARAMS["test_size"],
        random_state=PARAMS["random_state"],
    )

    model = build_model(PARAMS)

    with mlflow.start_run(run_name=f"{PARAMS['model']}_alpha={PARAMS['alpha']}") as run:
        mlflow.log_params({
            **PARAMS,
            "n_samples": len(df),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "features": ",".join(FEATURE_COLS),
            **provenance,
        })

        model.fit(X_train, y_train)
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        median_price = float(y_train.median())
        baseline_pred = np.full(len(y_test), median_price)

        train_metrics = evaluate(y_train, y_pred_train)
        test_metrics = evaluate(y_test, y_pred_test)
        baseline_metrics = evaluate(y_test, baseline_pred)

        mlflow.log_metrics({f"train_{k}": v for k, v in train_metrics.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.log_metrics({f"baseline_test_{k}": v for k, v in baseline_metrics.items()})
        mlflow.log_param("baseline_train_median", median_price)

        print("\nМетрики на train:", train_metrics)
        print("Метрики на test: ", test_metrics)
        print("Метрики медианного прогноза на test:", baseline_metrics)

        fitted_pipe = model.regressor_ if PARAMS["log_target"] else model
        reg = fitted_pipe.named_steps["regressor"]
        if hasattr(reg, "coef_"):
            coefs = dict(zip(FEATURE_COLS, map(float, reg.coef_), strict=True))
            mlflow.log_dict(coefs, "coefficients.json")
            print("Коэффициенты (на стандартизованных признаках):", coefs)

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            input_example=X_train.head(3),
            serialization_format="cloudpickle",
        )

        with tempfile.TemporaryDirectory() as tmp:
            pred_path = os.path.join(tmp, "test_predictions.csv")
            pd.DataFrame({
                **{c: X_test[c].values for c in FEATURE_COLS},
                "y_true": y_test.values,
                "y_pred": y_pred_test,
                "baseline_pred": baseline_pred,
                "abs_error": np.abs(y_test.values - y_pred_test),
            }).to_csv(pred_path, index=False)
            mlflow.log_artifact(pred_path, artifact_path="predictions")

        print(f"\nMLflow run_id: {run.info.run_id}")
        if test_metrics["mae"] < baseline_metrics["mae"]:
            version = mlflow.register_model(model_info.model_uri, REGISTERED_MODEL_NAME).version
            client = MlflowClient()
            client.set_model_version_tag(REGISTERED_MODEL_NAME, version, "stage", CHAMPION_TAG)
            client.set_registered_model_alias(REGISTERED_MODEL_NAME, CHAMPION_TAG, version)
            print(f"Модель {REGISTERED_MODEL_NAME} версии {version} получила алиас {CHAMPION_TAG}.")
        else:
            print("MAE медианного прогноза не улучшена. Действующий champion сохранён.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Путь к CSV с сырыми или подготовленными признаками")
    parser.add_argument("--tracking-uri", help="Адрес сервера MLflow или URI локальной базы SQLite")
    args = parser.parse_args()
    train(data_path=args.data, tracking_uri=args.tracking_uri)
