# DSA210 Term Project

A data science project exploring ... using my personal data.

## Motivation
The topic and motivation will be defined in the first phase of the project.

## Data Source
All data is about me, from 2021-08-08 to 2026-12-17 (1,958 days).

| Source | What it gives | How it was collected | In this repo? |
|---|---|---|---|
| Apple Health (iPhone) | Daily steps, distance, floors climbed, active energy, walking speed, headphone volume, active hours, first and last step hour | Health app export (`export.xml`), aggregated per day | No (personal) |
| Personal outing log | Days I went out, the type of outing and the hours I was out | Filled by hand from my photo dates and locations, calendar and messages | No (personal) |
| Istanbul weather | Daily max, min and mean temperature, precipitation, daylight hours | [Open-Meteo historical archive](https://open-meteo.com/en/docs/historical-weather-api) | Yes, `data/weather_istanbul.csv` |
| Turkish public holidays | Holiday flag per day | `holidays` Python package | Generated |

Outing types, from nearest to farthest: `kampus_ici_yakini` (an outing that starts and ends at campus, beyond a normal school day), `sehir_ici_gezi` (another district of Istanbul), `sehir_disi_gezi` (another city in Turkey), `yurt_disi_gezi` (abroad). Days with no row in the log are normal days (`none`). The log skips some middle days of trips, so an unlogged day between two out-of-town or abroad days to the same place, at most 4 days apart, is flagged `trip_gap` and left out of the normal-day group in the comparisons. When a day has several outings, the farthest one is kept and the hours are combined. Istanbul weather is left empty for days spent abroad.

`src/build_dataset.py` joins everything into one row per day (`data/daily_dataset.csv`, kept local):

```
pip install -r requirements.txt
python src/build_dataset.py --health data/daily_health.csv --outings data/gezi_log.xlsx --out data/daily_dataset.csv
```

## Research Question and Hypothesis
- **Question:** ...
- **H₀:** ...
- **H₁:** ...

## Methods
1. Data collection and cleaning
2. Exploratory data analysis (EDA)
3. Hypothesis testing
4. Machine learning

## Findings
Results will be added after the analysis is complete.

## Limitations and Future Work
To be discussed after the results are finalized.
