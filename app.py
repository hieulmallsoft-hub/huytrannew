from __future__ import annotations

import csv
import json
import math
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "real" / "groundwater_weather_real.csv"
RESULTS_DIR = BASE_DIR / "forecast_results"
STATIC_DIR = BASE_DIR / "ui"

MODELS = ["Hybrid", "VAR", "LSTM-14", "LSTM-30"]
HORIZONS = [1, 3, 7, 14]
PORT = 8000


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def to_float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def metric_row(model: str, horizon: int) -> dict[str, float | int | str] | None:
    path = RESULTS_DIR / f"{model}_h{horizon}.csv"
    if not path.exists():
        return None

    rows = read_rows(path)
    pairs = [
        (to_float(row["actual"]), to_float(row["predicted"]))
        for row in rows
        if row.get("actual") and row.get("predicted")
    ]
    pairs = [(actual, pred) for actual, pred in pairs if not math.isnan(actual) and not math.isnan(pred)]
    if not pairs:
        return None

    errors = [actual - pred for actual, pred in pairs]
    actuals = [actual for actual, _ in pairs]
    mae = sum(abs(error) for error in errors) / len(errors)
    rmse = math.sqrt(sum(error * error for error in errors) / len(errors))
    mean_actual = sum(actuals) / len(actuals)
    ss_tot = sum((actual - mean_actual) ** 2 for actual in actuals)
    ss_res = sum(error * error for error in errors)
    r2 = 1 - ss_res / ss_tot if ss_tot else 0.0

    return {
        "model": model,
        "horizon": horizon,
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "rows": len(pairs),
    }


def summary() -> dict[str, object]:
    rows = read_rows(DATA_PATH)
    levels = [to_float(row["groundwater_level"]) for row in rows]
    rainfall = [to_float(row["rainfall_mm"]) for row in rows]
    temperatures = [to_float(row["temperature_c"]) for row in rows]
    dates = [row["date"] for row in rows if row.get("date")]

    metrics = [
        row
        for model in MODELS
        for horizon in HORIZONS
        if (row := metric_row(model, horizon)) is not None
    ]
    h14 = sorted((row for row in metrics if row["horizon"] == 14), key=lambda row: row["rmse"])

    return {
        "dataset": {
            "rows": len(rows),
            "startDate": min(dates),
            "endDate": max(dates),
            "minLevel": round(min(levels), 2),
            "maxLevel": round(max(levels), 2),
            "avgRainfall": round(sum(rainfall) / len(rainfall), 2),
            "avgTemperature": round(sum(temperatures) / len(temperatures), 2),
        },
        "models": MODELS,
        "horizons": HORIZONS,
        "metrics": metrics,
        "bestH14": h14[0] if h14 else None,
    }


def observations(limit: int) -> list[dict[str, float | str]]:
    rows = read_rows(DATA_PATH)[-limit:]
    return [
        {
            "date": row["date"],
            "level": to_float(row["groundwater_level"]),
            "rainfall": to_float(row["rainfall_mm"]),
            "temperature": to_float(row["temperature_c"]),
        }
        for row in rows
    ]


def forecast(model: str, horizon: int) -> dict[str, object]:
    if model not in MODELS:
        raise ValueError("Unsupported model")
    if horizon not in HORIZONS:
        raise ValueError("Unsupported horizon")

    rows = read_rows(RESULTS_DIR / f"{model}_h{horizon}.csv")
    return {
        "model": model,
        "horizon": horizon,
        "metric": metric_row(model, horizon),
        "rows": [
            {
                "date": row["date"],
                "actual": to_float(row["actual"]),
                "predicted": to_float(row["predicted"]),
                "error": to_float(row["error"]),
            }
            for row in rows
        ],
    }


class DashboardHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(BASE_DIR), **kwargs)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_json(self, data: object, status: HTTPStatus = HTTPStatus.OK) -> None:
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def send_error_json(self, message: str, status: HTTPStatus = HTTPStatus.BAD_REQUEST) -> None:
        self.send_json({"detail": message}, status)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        query = parse_qs(parsed.query)

        try:
            if path == "/":
                self.path = "/ui/index.html"
                return super().do_GET()
            if path == "/api/summary":
                return self.send_json(summary())
            if path == "/api/observations":
                limit = int(query.get("limit", ["365"])[0])
                limit = min(max(limit, 30), 3000)
                return self.send_json(observations(limit))
            if path == "/api/forecast":
                model = query.get("model", ["Hybrid"])[0]
                horizon = int(query.get("horizon", ["14"])[0])
                return self.send_json(forecast(model, horizon))
            if path.startswith("/api/plot/"):
                model = path.rsplit("/", 1)[-1]
                if model not in MODELS:
                    return self.send_error_json("Unsupported model")
                self.path = f"/forecast_results/{model}_predictions.png"
                return super().do_GET()
            return super().do_GET()
        except FileNotFoundError as exc:
            self.send_error_json(f"Missing file: {exc.filename}", HTTPStatus.NOT_FOUND)
        except (KeyError, ValueError) as exc:
            self.send_error_json(str(exc))


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", PORT), DashboardHandler)
    print(f"Dashboard running at http://127.0.0.1:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()
