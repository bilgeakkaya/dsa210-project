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
| Academic calendar | Term, final exam, break and summer dates, plus my internship month | Ministry of Education calendars for high school, [Sabancı University academic calendar](https://www.sabanciuniv.edu/en/academic-calendar) from 2024 | Yes, `data/academic_calendar.csv` |

Outing types, from nearest to farthest: `kampus_ici_yakini` (an outing that starts and ends at campus, beyond a normal school day), `sehir_ici_gezi` (another district of Istanbul), `sehir_disi_gezi` (another city in Turkey), `yurt_disi_gezi` (abroad). Days with no row in the log are normal days (`none`). The log skips some middle days of trips, so an unlogged day between two out-of-town or abroad days to the same place, at most 4 days apart, is flagged `trip_gap` and left out of the normal-day group in the comparisons. When a day has several outings, the farthest one is kept and the hours are combined. Istanbul weather is left empty for days spent abroad.

`src/build_dataset.py` joins everything into one row per day (`data/daily_dataset.csv`, kept local):

```
pip install -r requirements.txt
python src/build_dataset.py --health data/daily_health.csv --outings data/gezi_log.xlsx --out data/daily_dataset.csv
```

### Data cleaning
- Every day from 2021-08-08 to 2026-12-17 is present once, with no missing step counts.
- **Phones collected at school:** my high school collected phones, so steps taken during lessons are missing. The median between 09:00 and 15:00 on school days is 0 in 2021-22 and 46 in 2022-23, and it jumps to 1,736 from 2023-12-05. The 404 school days before that date are flagged `phone_collected`, and comparisons start on 2023-12-05.
- Each day has a `life_stage` (high school, exam prep year, before university, university) and an `academic_period` (term, exams, break, summer, internship).
- Active energy starts on 2022-11-23, so it is empty before that date.

## Exploratory Data Analysis
Charts show medians, because a few very active days pull the mean up. `src/eda.py` draws all of them:

```
python src/eda.py --data data/daily_dataset.csv --out figures
```

![Median daily steps in each month, 2021 to 2026](figures/monthly_steps.png)

![Weekday and weekend steps in the exam prep year and at university](figures/weekday_weekend.png)

![Steps in term, final exams, breaks, summer and internship at university](figures/academic_periods.png)

![Steps by type of outing](figures/outing_types.png)

![Steps on dry and rainy days](figures/rain.png)

These are first descriptive results. Hypothesis tests come next.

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
