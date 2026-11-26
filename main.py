from __future__ import annotations

import asyncio
import csv
import os
from collections import deque
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .rules import RULE_NAMES, evaluate_transaction


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_INDEX = PROJECT_ROOT / "frontend" / "index.html"
DEFAULT_DATASETS = {
    "train": Path(os.getenv("FRAUD_TRAIN_CSV", r"D:\archive\fraudTrain.csv")),
    "test": Path(os.getenv("FRAUD_TEST_CSV", r"D:\archive\fraudTest.csv")),
}


def _empty_confusion() -> dict[str, int]:
    return {"tp": 0, "fp": 0, "fn": 0, "tn": 0}


def _metrics(confusion: dict[str, int]) -> dict[str, int | float]:
    tp, fp, fn, tn = (
        confusion["tp"],
        confusion["fp"],
        confusion["fn"],
        confusion["tn"],
    )
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        **confusion,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


class StartRequest(BaseModel):
    dataset: str = "train"
    limit: int | None = Field(default=1000, ge=1, le=1_000_000)
    rate: int = Field(default=25, ge=1, le=1000)


class ReplayManager:
    def __init__(self, datasets: dict[str, Path]) -> None:
        self.datasets = datasets
        self.status = "idle"
        self.dataset: str | None = None
        self.processed = 0
        self.limit: int | None = None
        self.rate = 25
        self.error: str | None = None
        self.transactions: deque[dict[str, Any]] = deque(maxlen=500)
        self.rule_counts = {name: _empty_confusion() for name in RULE_NAMES}
        self.overall = _empty_confusion()
        self.recent_by_card: dict[str, list[int]] = {}
        self._task: asyncio.Task[None] | None = None
        self._resume = asyncio.Event()
        self._resume.set()
        self._lock = asyncio.Lock()
        self._sockets: set[WebSocket] = set()

    def snapshot(self, include_transactions: bool = True) -> dict[str, Any]:
        fraud_count = self.overall["tp"] + self.overall["fn"]
        data = {
            "status": self.status,
            "dataset": self.dataset,
            "processed": self.processed,
            "limit": self.limit,
            "rate": self.rate,
            "error": self.error,
            "fraud_count": fraud_count,
            "fraud_rate": round(fraud_count / self.processed, 4)
            if self.processed
            else 0.0,
            "overall": _metrics(self.overall),
            "rules": {
                name: _metrics(counts) for name, counts in self.rule_counts.items()
            },
        }
        if include_transactions:
            data["transactions"] = list(self.transactions)
        return data

    async def broadcast(self, message: dict[str, Any]) -> None:
        stale: list[WebSocket] = []
        for socket in tuple(self._sockets):
            try:
                await socket.send_json(message)
            except (RuntimeError, WebSocketDisconnect):
                stale.append(socket)
        for socket in stale:
            self._sockets.discard(socket)

    async def start(self, request: StartRequest) -> None:
        path = self.datasets.get(request.dataset)
        if path is None:
            raise HTTPException(status_code=400, detail="Choose train or test dataset")
        if not path.is_file():
            raise HTTPException(
                status_code=404, detail=f"Dataset file not found: {path}"
            )
        async with self._lock:
            if self.status in {"running", "paused"}:
                raise HTTPException(status_code=409, detail="Replay is already active")
            self.status = "running"
            self.dataset = request.dataset
            self.processed = 0
            self.limit = request.limit
            self.rate = request.rate
            self.error = None
            self.transactions.clear()
            self.rule_counts = {name: _empty_confusion() for name in RULE_NAMES}
            self.overall = _empty_confusion()
            self.recent_by_card.clear()
            self._resume.set()
            self._task = asyncio.create_task(self._run(path, request.limit))
        await self.broadcast({"type": "state", "data": self.snapshot()})

    async def pause(self) -> None:
        if self.status != "running":
            raise HTTPException(status_code=409, detail="Replay is not running")
        self._resume.clear()
        self.status = "paused"
        await self.broadcast({"type": "state", "data": self.snapshot()})

    async def resume(self) -> None:
        if self.status != "paused":
            raise HTTPException(status_code=409, detail="Replay is not paused")
        self.status = "running"
        self._resume.set()
        await self.broadcast({"type": "state", "data": self.snapshot()})

    async def stop(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
        self.status = "stopped"
        self._resume.set()
        await self.broadcast({"type": "state", "data": self.snapshot()})

    def _record(self, row: dict[str, str]) -> dict[str, Any]:
        hits, actual = evaluate_transaction(row, self.recent_by_card)
        detected = bool(hits)
        outcome = (
            "tp" if detected and actual else
            "fp" if detected else
            "fn" if actual else "tn"
        )
        try:
            occurred_at = str(row["trans_date_trans_time"])
            amount = float(row["amt"])
            latitude = float(row["lat"])
            longitude = float(row["long"])
            merchant_latitude = float(row["merch_lat"])
            merchant_longitude = float(row["merch_long"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Transaction is missing valid display fields") from exc

        self.overall[outcome] += 1
        for rule_name in RULE_NAMES:
            flagged = rule_name in hits
            rule_outcome = (
                "tp" if flagged and actual else
                "fp" if flagged else
                "fn" if actual else "tn"
            )
            self.rule_counts[rule_name][rule_outcome] += 1

        card_number = str(row.get("cc_num", ""))
        transaction = {
            "id": str(row.get("trans_num", self.processed)),
            "timestamp": occurred_at,
            "amount": amount,
            "merchant": str(row.get("merchant", "Unknown")),
            "category": str(row.get("category", "unknown")),
            "card_last4": card_number[-4:],
            "actual_fraud": bool(actual),
            "detected": detected,
            "rules": hits,
            "latitude": latitude,
            "longitude": longitude,
            "merchant_latitude": merchant_latitude,
            "merchant_longitude": merchant_longitude,
        }
        self.processed += 1
        self.transactions.appendleft(transaction)
        return transaction

    async def _run(self, path: Path, limit: int | None) -> None:
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as source:
                reader = csv.DictReader(source)
                required = {
                    "trans_date_trans_time",
                    "cc_num",
                    "amt",
                    "lat",
                    "long",
                    "merch_lat",
                    "merch_long",
                    "trans_num",
                    "merchant",
                    "category",
                    "is_fraud",
                }
                missing = required.difference(reader.fieldnames or [])
                if missing:
                    raise ValueError(
                        "CSV is missing required columns: " + ", ".join(sorted(missing))
                    )

                while limit is None or self.processed < limit:
                    await self._resume.wait()
                    rows = await asyncio.to_thread(_read_batch, reader, 25)
                    if not rows:
                        self.status = "completed"
                        break
                    for row in rows:
                        await self._resume.wait()
                        if limit is not None and self.processed >= limit:
                            break
                        transaction = self._record(row)
                        await self.broadcast(
                            {
                                "type": "transaction",
                                "transaction": transaction,
                                "data": self.snapshot(include_transactions=False),
                            }
                        )
                        await asyncio.sleep(1 / self.rate)
                else:
                    self.status = "completed"
        except asyncio.CancelledError:
            raise
        except (OSError, csv.Error, ValueError) as exc:
            self.status = "error"
            self.error = str(exc)
        finally:
            if self.status == "running":
                self.status = "completed"
            await self.broadcast({"type": "state", "data": self.snapshot()})


def _read_batch(reader: csv.DictReader, size: int) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for _ in range(size):
        try:
            rows.append(next(reader))
        except StopIteration:
            break
    return rows


manager = ReplayManager(DEFAULT_DATASETS)


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    await manager.stop()


app = FastAPI(title="Real-Time Transaction Fraud Monitor", lifespan=lifespan)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(FRONTEND_INDEX)


@app.get("/api/datasets")
async def datasets() -> dict[str, Any]:
    return {
        "datasets": [
            {"id": key, "available": path.is_file(), "name": path.name}
            for key, path in manager.datasets.items()
        ]
    }


@app.get("/api/dashboard")
async def dashboard() -> dict[str, Any]:
    return manager.snapshot(include_transactions=False)


@app.post("/api/replay/start")
async def start_replay(request: StartRequest) -> dict[str, Any]:
    await manager.start(request)
    return manager.snapshot()


@app.post("/api/replay/pause")
async def pause_replay() -> dict[str, Any]:
    await manager.pause()
    return manager.snapshot()


@app.post("/api/replay/resume")
async def resume_replay() -> dict[str, Any]:
    await manager.resume()
    return manager.snapshot()


@app.post("/api/replay/stop")
async def stop_replay() -> dict[str, Any]:
    await manager.stop()
    return manager.snapshot()


@app.websocket("/ws")
async def websocket_endpoint(socket: WebSocket) -> None:
    await socket.accept()
    manager._sockets.add(socket)
    await socket.send_json(
        {"type": "state", "data": manager.snapshot(include_transactions=False)}
    )
    try:
        while True:
            await socket.receive_text()
    except WebSocketDisconnect:
        manager._sockets.discard(socket)
