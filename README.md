# Navapur Food Delivery Time

AI Confluence 2026 Hackathon, IIT Guwahati. The task is to predict how many minutes each food order took to arrive. The score is RMSE in minutes, and lower is better.

| Model | RMSE on hidden training orders |
|---|---|
| Always guess the average | 18.43 |
| Physical model only | 5.02 |
| **Final blend** | **4.90** |

These scores come from 20% of the training orders that were hidden from every step that learns from delivery times inside the notebook. There are three exceptions: the river line, the evening traffic areas and the model settings were chosen earlier using all training orders, so the score may be slightly optimistic.

## Idea

The dataset hides a small city. We rebuild it, then describe a delivery the way it happens:

`time = kitchen + road distance x pace + handover`

LightGBM and CatBoost then learn what this physical model misses.

## Discoveries and evidence

1. **A river with three bridges.** Trips under 1.5 km take 27.5 minutes on one side of the river and 50.4 minutes across it. `scripts/fit_river.py` finds the river and all three bridges from delivery times alone. Moving the line by 0.5 km, or removing any one bridge, makes the fit clearly worse.
2. **Restaurants can be recovered.** IDs were removed, but each restaurant repeats with about 10 m of GPS noise. Clustering finds about 560 of them.
3. **Kitchens slow down for 15 minutes.** Only orders placed at the same restaurant in the previous 15 minutes add cooking time.
4. **Riders can be recovered.** Ratings change once a week and follow a wave of about 9 weeks. With vehicle, age and last drop location, this separates 157 rider profiles.
5. **Some riders press "delivered" early.** On about 70% of their orders the recorded time is far too short. No feature we tried predicts which orders (AUC about 0.5), so we predict their average.
6. **Partner systems differ.** One partner logs time in UTC. Another rounds ratings to 0.5, and its missing ages belong to whole riders, not random orders.
7. **Evening traffic areas.** Three areas are slow from 6:00 pm to 9:30 pm.

## Files

| File | Purpose |
|---|---|
| `Navapur_Solution.ipynb` | The full solution. It creates `submission.csv` |
| `scripts/fit_river.py` | Finds the river and bridges from the raw data |
| `submission/submission.csv` | Predictions made by the notebook |
| `docs/project_description.md` | Method, discoveries and steps to reproduce |
| `requirements.txt` | Python packages |
| `data/` | Place for `train.csv` and `test.csv` |

## Reproduce

1. Open `Navapur_Solution.ipynb` in Google Colab.
2. Upload `train.csv` and `test.csv` in the Files panel.
3. Choose **Runtime → Run all**. No GPU is needed.
4. Download `submission.csv`.

Seeds and thread counts are fixed. A different processor or package version can still change predictions slightly.

To repeat the river search, put the two CSV files in `data/` and run `python scripts/fit_river.py` (about 3 minutes).

## Rules

No external data and no hand labels were used. The inputs of `test.csv` were used to count orders and find patterns, which the guidelines allow. Day effects and rider profiles are estimated from the whole data period. An AI coding assistant was used, which the guidelines also allow.
