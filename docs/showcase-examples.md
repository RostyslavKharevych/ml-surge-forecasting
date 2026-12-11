# Updated Rider / Driver examples

Based on `feat/updated-frontend` (ef4721d), this change replaces Mariah Carey (December 17, 2024) with the Barclays concert on September 27, 2025, and the August 26 Mets example with the September 16, 2025 game. The Zach Bryan example is unchanged. Both replacements are held-out examples, chosen after reviewing test results for more illustrative curve shapes; they are not an unbiased sample of overall accuracy.

The Barclays concert is NBA YoungBoy, verified against the venue listing: https://www.barclayscenter.com/events/detail/nba-youngboy-2025. Its title is retained in the showcase specification so exports preserve the verified name.

## What improved, and what did not

Across each full eight-bucket window, Barclays September 27 has MAE of 19.88 weighted pickups, $3.54 fare, and $2.80 driver pay. Citi September 16 has MAE of 8.85 weighted pickups, $14.53 fare, and $10.68 driver pay. The Citi example follows the pattern better but still overpredicts fares and payouts. Do not describe these examples as proof of uniformly accurate price predictions.

The 24-hour showcase stops at midnight as in Ross's exporter: the September 27 chart shows seven prediction buckets; its eighth is at 00:00 the next day. Event Explorer and map history retain all eight. Full-window metrics above include all eight buckets.

## Reproduce

Provide complete `data/interim/cleaned_venue_trips_2025-09.parquet` using the existing ingestion and cleaning functions and current venue zone configuration. Alternatively the existing exporter supports a processed master feature matrix. From the repository root:

```sh
python -m scripts.export_showcase_week \
  --event-id BARCLAYS_20250927_1900 \
  --event-id CITI_FIELD_20250916_1910
```

Selective rebuilding preserves the cached Zach Bryan example without requiring its 2024 processing inputs. For held-out events, the exporter can obtain event metadata from `events_2025.parquet` and predictions from `predictions_2025.parquet` even when the full modeling dataset is absent. Full rebuilds of training-period examples still require the original datasets.

The replacement series were rebuilt from the official September 2025 FHVHV file, applying the existing `clean_venue_dataframe` and `aggregate_venue_demand` functions. Displayed event-window demand exactly matches the saved actuals; fares, pay, and model outputs match within rounding to cents. Models, prediction artifacts, baselines, and measured outcomes were not altered. Existing map history already covers both replacements; a null fare for a bucket with no valid recorded fare remains unavailable rather than invented.
