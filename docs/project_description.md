# Project description

**Title:** Rebuilding Navapur: predicting delivery time from a hidden river, kitchens and riders

## Method

We model each delivery as kitchen time + road distance x pace + handover time. Each part has small learned effects for the restaurant, time of day, day, rider and building. Effects with little data are pulled towards zero. LightGBM and CatBoost then learn the remaining error, and the final prediction is their average.

Before modelling, we clean three partner formats, recover restaurants and buildings by clustering coordinates, measure road distance through the nearest bridge, count recent orders per kitchen, and recover rider profiles from weekly ratings and movement.

## Discoveries

- A hidden river splits the city and has only three crossings. Trips under 1.5 km take 27.5 minutes on the same side and 50.4 minutes across it.
- About 560 restaurants can be recovered from coordinates.
- Only orders from the previous 15 minutes slow a kitchen.
- Rider ratings change weekly in a wave of about 9 weeks, which reveals 157 rider profiles.
- Some riders mark about 70% of orders as delivered early. No feature we tried predicts which ones.
- One partner logs time in UTC. Three areas have evening traffic.

## Validation

We hid 20% of the training orders and predicted them the same way as the test file. RMSE was 4.90 minutes, against 18.43 for always guessing the average. The river line, the evening traffic areas and the model settings were chosen earlier using all training orders, so this score may be slightly optimistic.

## Reproduction

1. Open the Colab notebook and upload `train.csv` and `test.csv`.
2. Choose Runtime → Run all. No GPU is needed.
3. The notebook writes `submission.csv`.

Seeds, thread counts and the versions of LightGBM and CatBoost are fixed. No external data was used.
