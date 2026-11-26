from app.main import ReplayManager, StartRequest
from app.rules import evaluate_transaction


def transaction(**overrides):
    row = {
        "trans_date_trans_time": "2020-01-01 12:00:00",
        "cc_num": "1234567890123456",
        "amt": "25.50",
        "lat": "40.0",
        "long": "-75.0",
        "merch_lat": "40.1",
        "merch_long": "-75.1",
        "is_fraud": "0",
        "trans_num": "test-id",
        "merchant": "Example Store",
        "category": "grocery_pos",
    }
    return {**row, **overrides}


def test_rules_identify_amount_time_and_distance():
    row = transaction(
        trans_date_trans_time="2020-01-01 02:00:00",
        amt="1500",
        merch_lat="42.0",
        merch_long="-75.0",
    )
    hits, actual = evaluate_transaction(row, {})
    assert set(hits) == {"high_amount", "unusual_hour", "distant_location"}
    assert actual == 0


def test_rapid_repeat_uses_same_card_and_ten_minute_window():
    recent = {}
    evaluate_transaction(transaction(), recent)
    hits, _ = evaluate_transaction(transaction(amt="3"), recent)
    assert "rapid_repeat" in hits

    late_row = transaction(
        trans_date_trans_time="2020-01-01 12:11:00",
        is_fraud="1",
    )
    hits, actual = evaluate_transaction(late_row, recent)
    assert "rapid_repeat" not in hits
    assert actual == 1


def test_replay_manager_tracks_confusion_matrix(tmp_path):
    path = tmp_path / "transactions.csv"
    path.write_text(
        "trans_date_trans_time,cc_num,amt,lat,long,merch_lat,merch_long,"
        "trans_num,merchant,category,is_fraud\n"
        "2020-01-01 12:00:00,1234,10,40,-75,40.1,-75.1,id1,Shop,grocery,0\n",
        encoding="utf-8",
    )
    manager = ReplayManager({"train": path})

    import asyncio

    async def run():
        await manager.start(StartRequest(dataset="train", limit=1, rate=1000))
        await manager._task
        return manager.snapshot()

    snapshot = asyncio.run(run())
    assert snapshot["status"] == "completed"
    assert snapshot["processed"] == 1
    assert snapshot["overall"]["tn"] == 1
    assert snapshot["transactions"][0]["card_last4"] == "1234"
