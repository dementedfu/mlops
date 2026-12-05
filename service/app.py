# автор: Ильяков Максим, МО25-1м

import argparse
from contextlib import closing
from datetime import datetime
import json
import math
import os
import sqlite3
from logging.config import dictConfig
from pathlib import Path
from time import perf_counter

from flask import Flask, g, render_template, request
from werkzeug.exceptions import HTTPException

dictConfig(
    {
        "version": 1,
        "formatters": {
            "default": {
                "format": "[%(asctime)s] %(levelname)s in %(module)s: %(message)s",
            }
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "stream": "ext://sys.stdout",
                "formatter": "default",
            },
            "file": {
                "class": "logging.FileHandler",
                "filename": "service/flask.log",
                "encoding": "utf-8",
                "formatter": "default",
            },
        },
        "root": {"level": "DEBUG", "handlers": ["console", "file"]},
    }
)

app = Flask(__name__)

import dotenv
config = {
    **dotenv.dotenv_values('.env.example'),
    **{k: v for k, v in dotenv.dotenv_values('.env').items() if v is not None},
    **os.environ,
}

from flask_cors import CORS
cors = CORS(app, resources={r"/api/*": {"origins": config.get("ORIGIN", "http://localhost:5500")}})

from flask_httpauth import HTTPTokenAuth
auth = HTTPTokenAuth(scheme='Bearer')
tokens = {config['APP_TOKEN']: "user1"}


@auth.verify_token
def verify_token(token):
    if token in tokens:
        return tokens[token]


if __package__:
    from . import predict as prediction_models
    from .catalog_chat import DEFAULT_CATALOG, get_catalog_chat
else:
    import predict as prediction_models
    from catalog_chat import DEFAULT_CATALOG, get_catalog_chat

MODEL_NAME = config.get("MODEL_NAME", "baseline_const")
DB_PATH = "service/predictions.db"

app.config["model_name"] = MODEL_NAME
app.config["predictor"] = None


# хранение журнала предсказаний
def get_db_connection() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Создает таблицу логов предсказаний в SQLite, если её еще нет."""
    with closing(get_db_connection()) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                model TEXT NOT NULL,
                status TEXT NOT NULL,
                raw_input TEXT NOT NULL,
                features TEXT,
                prediction INTEGER,
                error TEXT,
                latency_ms REAL,
                http_status INTEGER,
                model_version TEXT
            )
            """
        )
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(prediction_logs)")}
        for column, sql_type in (
            ("latency_ms", "REAL"), ("http_status", "INTEGER"), ("model_version", "TEXT")
        ):
            if column not in columns:
                conn.execute(f"ALTER TABLE prediction_logs ADD COLUMN {column} {sql_type}")


def log_prediction(
    raw_input: dict,
    features: dict | None,
    output_price: int | None,
    status: str,
    error: str | None = None,
    *,
    latency_ms: float | None = None,
    http_status: int | None = None,
    model_version: str | None = None,
):
    """Записывает вход и выход модели в SQLite."""
    with closing(get_db_connection()) as conn, conn:
        conn.execute(
            """
            INSERT INTO prediction_logs (
                timestamp, model, status, raw_input, features, prediction, error, latency_ms, http_status,
                model_version
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                app.config.get("model_name", MODEL_NAME),
                status,
                json.dumps(raw_input, ensure_ascii=False),
                json.dumps(features, ensure_ascii=False) if features else None,
                output_price,
                error,
                latency_ms,
                http_status,
                model_version,
            ),
        )


def get_dashboard_data(limit: int = 100) -> tuple[list[dict], dict]:
    """Возвращает последние записи и агрегированную статистику из SQLite."""
    with closing(get_db_connection()) as conn:
        stats_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) AS ok_count,
                AVG(CASE WHEN status = 'success' THEN prediction END) AS avg_price,
                COUNT(http_status) AS measured_http,
                SUM(CASE WHEN http_status BETWEEN 500 AND 599 THEN 1 ELSE 0 END) AS server_errors
            FROM prediction_logs
            """
        ).fetchone()

        rows = conn.execute(
            """
            SELECT id, timestamp, model, status, raw_input, features, prediction, error, latency_ms,
                   http_status, model_version
            FROM prediction_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    records = []
    for r in rows:
        records.append({
            "id": r["id"],
            "timestamp": r["timestamp"],
            "model": r["model"],
            "status": r["status"],
            "raw_input": json.loads(r["raw_input"]) if r["raw_input"] else {},
            "features": json.loads(r["features"]) if r["features"] else None,
            "prediction": r["prediction"],
            "error": r["error"],
            "latency_ms": r["latency_ms"],
            "http_status": r["http_status"],
            "model_version": r["model_version"],
        })

    latencies = sorted(row["latency_ms"] for row in records if row["latency_ms"] is not None)
    ok_count = stats_row["ok_count"] or 0
    measured_http = stats_row["measured_http"]
    stats = {
        "total": stats_row["total"] or 0,
        "ok_count": ok_count,
        "error_count": stats_row["total"] - ok_count,
        "avg_price": stats_row["avg_price"] or 0,
        "p95_ms": latencies[math.ceil(0.95 * len(latencies)) - 1] if latencies else None,
        "latency_sample": len(latencies),
        "server_error_pct": 100 * stats_row["server_errors"] / measured_http if measured_http else None,
        "measured_http": measured_http,
    }
    return records, stats


init_db()


# маршруты сервиса
@app.route("/")
def index():
    return render_template("index.html")


@app.get("/chat")
def chat_page():
    return render_template("chat.html")


@app.post("/api/chat")
@auth.login_required
def ask_chat():
    data = request.get_json(silent=True)
    question = data.get("question") if isinstance(data, dict) else None
    if not isinstance(question, str) or not 1 <= len(question.strip()) <= 1000:
        return {"error": "Введите вопрос длиной от 1 до 1000 символов."}, 400

    try:
        chat = get_catalog_chat(
            Path(config.get("CHAT_CATALOG_PATH") or DEFAULT_CATALOG).resolve(),
            config.get("OLLAMA_URL", "http://127.0.0.1:11434"),
            config.get("OLLAMA_EMBED_MODEL", "embeddinggemma"),
            config.get("OLLAMA_CHAT_MODEL", "qwen2.5:0.5b"),
            float(config.get("CHAT_MIN_SCORE", "0.45")),
        )
        return chat.answer(question.strip())
    except Exception:
        app.logger.exception("Ошибка чата каталога")
        return {"error": "Чат временно недоступен. Проверьте конфигурацию Ollama и каталог."}, 503


@app.route("/api/numbers", methods=["POST"])
@auth.login_required
def process_numbers():
    g.prediction_started = perf_counter()
    g.prediction_log = {"raw_input": {}, "features": None, "output_price": None}
    try:
        data = request.get_json()
    except HTTPException as exc:
        g.prediction_log["error"] = exc.name
        raise

    fields = ("area", "total_floors", "rooms", "floor")
    if isinstance(data, dict):
        g.prediction_log["raw_input"] = {
            key: data[key] for key in fields if key in data and isinstance(data[key], (int, float, str))
        }

    try:
        total_meters = float(data["area"])
        floors_count = int(data["total_floors"])
        rooms = int(data["rooms"])
        floor = int(data["floor"])
        if (
            not math.isfinite(total_meters) or total_meters <= 0
            or rooms < 0 or not 1 <= floor <= floors_count
        ):
            raise ValueError("Характеристики квартиры вне допустимого диапазона")
    except (ValueError, KeyError, TypeError, OverflowError):
        g.prediction_log["error"] = "Некорректные характеристики квартиры"
        return {"status": "error", "data": "Ошибка парсинга данных"}

    features = {
        "total_meters": total_meters,
        "floors_count": floors_count,
        "rooms_1": rooms == 1,
        "rooms_2": rooms == 2,
        "rooms_3": rooms == 3,
        "first_floor": floor == 1,
        "last_floor": floor == floors_count,
    }
    g.prediction_log["features"] = features
    row = [features[name] for name in prediction_models.FEATURES]

    if app.config["predictor"] is None:
        try:
            app.config["predictor"] = prediction_models.get_predictor(app.config["model_name"])
        except Exception:
            app.logger.exception("Не удалось загрузить модель")
            g.prediction_log["error"] = "Модель недоступна"
            return {"status": "error", "data": "Модель недоступна"}, 503

    predictor = app.config["predictor"]
    g.prediction_log["model_version"] = getattr(predictor, "model_version", None)
    try:
        price = int(predictor([row])[0])
        if price <= 0:
            raise ValueError("Цена должна быть положительной")
    except NotImplementedError as exc:
        g.prediction_log["error"] = str(exc)
        return {"status": "error", "data": str(exc)}, 501
    except Exception:
        app.logger.exception("Ошибка предсказания")
        g.prediction_log["error"] = "Ошибка предсказания"
        return {"status": "error", "data": "Ошибка предсказания"}, 500

    g.prediction_log["output_price"] = price
    return {"status": "success", "data": price}


@app.after_request
def record_prediction(response):
    log = g.get("prediction_log")
    if log is not None:
        try:
            log_prediction(
                **log,
                status="success" if log["output_price"] is not None else "error",
                latency_ms=(perf_counter() - g.prediction_started) * 1000,
                http_status=response.status_code,
            )
        except sqlite3.Error:
            app.logger.exception("Не удалось записать запрос в журнал предсказаний")
    return response


@app.route("/dashboard")
def dashboard():
    records, stats = get_dashboard_data(limit=100)
    recent_prices = [row for row in records if row["prediction"] is not None][:24][::-1]
    return render_template(
        "dash.html",
        records=records,
        stats=stats,
        recent_prices=recent_prices,
        price_scale=max((abs(row["prediction"]) for row in recent_prices), default=0) or 1,
        active_model=app.config.get("model_name", MODEL_NAME),
        active_version=getattr(app.config["predictor"], "model_version", None),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m",
        "--model",
        help="Имя модели из service/predict.py или путь к сохранённой .pkl модели",
        default=MODEL_NAME,
    )
    args = parser.parse_args()

    app.config["model_name"] = args.model
    if args.model not in prediction_models.MODELS:
        parser.error(f"Неизвестная модель: {args.model}")
    app.logger.info(f"Use model: {args.model}")
    app.run(debug=True, port=5500)
