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

These charts are descriptive. The differences are tested in [Findings](#findings).

## Research Question and Hypotheses
**Question:** How do my daily steps change with my university week, my outings and the weather?

| | H₀ (no effect) | H₁ |
|---|---|---|
| **1. Weekday** | At university, weekday and weekend steps have the same distribution | They differ (two-sided) |
| **2. Outing** | Steps on outing days are not higher than on normal days | Steps are higher on outing days (one-sided) |
| **3. Rain** | Steps on rainy days are not lower than on dry days | Steps are lower on rainy days (one-sided) |

## Methods
1. Data collection and cleaning
2. Exploratory data analysis (EDA)
3. Hypothesis testing
   - Step counts are skewed, so the tests compare ranks instead of means. Hypotheses 1 and 2 use the Mann-Whitney U test.
   - Hypotheses 1 and 3 use university term days without an outing. Hypothesis 2 uses all days since 2023-12-05, without the `trip_gap` days.
   - A rainy day has at least 1 mm of rain. In this sample 43% of weekend days were rainy but only 33% of weekdays, and I walk less on weekends anyway. Hypothesis 3 therefore uses a permutation test that compares days only within the same semester and day type.
   - The significance level is 0.05, and the three p-values are corrected with Holm's method.
   - Confidence intervals come from a bootstrap that resamples whole weeks, because nearby days are similar.
4. Machine learning

## Findings
**I walk more on weekdays and on outing days. I found no clear evidence that I walk less when it rains.**

![Difference in median daily steps for the three hypotheses](figures/hypothesis_tests.png)

| Hypothesis | Days compared | Median steps | Difference (95% CI) | Corrected p | Decision |
|---|---|---|---|---|---|
| 1. Weekday vs weekend | 316 vs 116 | 5,428 vs 2,548 | +2,880 (2,119 to 3,673) | < 0.001 | Reject H₀ |
| 2. Outing vs normal day | 99 vs 1,009 | 7,538 vs 3,091 | +4,447 (2,454 to 5,186) | < 0.001 | Reject H₀ |
| 3. Rainy vs dry day | 155 vs 277 | 4,422 vs 4,809 | -136 (-820 to 562) | 0.13 | Do not reject H₀ |

The rain difference is calculated within weekdays and weekends separately and then averaged, so it is smaller than the gap between the two medians.

I also checked whether the results depend on how the days were chosen:
- **Weekday:** in 51 of the 62 weeks that have both kinds of day, my median weekday was higher than my median weekend day. The result also holds without public holidays.
- **Outing:** the result holds when outing days are compared only with normal days from the same period and day type, and when the 12 days abroad are left out (median 6,048).
- **Rain:** the result stays non-significant for weekdays alone, for weekends alone, and when a rainy day means at least 5 mm or 10 mm.

`src/hypothesis_tests.py` runs all the tests and checks:

```
python src/hypothesis_tests.py --data data/daily_dataset.csv --out figures
```

## Limitations and Future Work
- The hypotheses were chosen after looking at the charts, and they are tested on the same days. New data would be a stronger test.
- Not rejecting H₀ for rain does not prove that rain has no effect. The interval still allows a drop of about 800 steps.
- The weather is one daily value for Istanbul, so it does not show whether it rained while I was outside.
- The phone only counts steps when I carry it.
- These are observations about one person. They show differences, not causes, and do not apply to other students.
