# Real-Time Transaction Fraud Monitor

Replay the supplied Kaggle `fraudTrain.csv` or `fraudTest.csv` as a transaction stream, inspect live rule alerts, and compare the rules with each row's `is_fraud` label.

## Run locally (Windows)

The supplied files are already available at `D:\archive\fraudTrain.csv` and `D:\archive\fraudTest.csv`. Leave them there, or configure alternate paths using `FRAUD_TRAIN_CSV` and `FRAUD_TEST_CSV`.

From the project root:

```powershell
py -m pip install -r backend\requirements.txt
cd backend
py -m uvicorn app.main:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Select a dataset, replay size, and speed, then use Start, Pause, Resume, and Stop. Leave the replay size blank to stream the full CSV; the large Kaggle files are read incrementally and are not copied into the project.

To check the supplied files and API without using the dashboard, visit `/api/datasets` and `/api/dashboard`.

## Detection and evaluation

The demo applies four transparent heuristics: transaction amount of at least $1,000, local transaction time before 5 AM or from 11 PM, home-to-merchant distance of at least 150 km, and another transaction on the same card within ten minutes. Any rule hit flags the transaction. Per-rule and overall confusion matrices, precision, recall, and F1 use the CSV's `is_fraud` label as ground truth.

These are illustrative rules, not a trained model or production fraud detector. The `rapid_repeat` rule uses the preceding rows in the selected dataset; replay ordering is the CSV order. Card numbers are only represented by their final four digits in the dashboard and are not persisted.

## Tests

```powershell
cd backend
py -m pytest -q
```
