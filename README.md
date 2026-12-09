# Gaussian process forecasts of atmospheric CO2

Can a Gaussian process forecast monthly CO2 at Mauna Loa better than a seasonal-naive forecast or a trend plus harmonics? The notebook forecasts 36 months ahead from eleven year-end cut-offs (December 2012 to December 2022), using only data available at each cut-off.

## Data

NOAA Global Monitoring Laboratory, monthly mean CO2 at Mauna Loa, `co2_mm_mlo.csv`, March 1958 to October 2026 (824 months), from https://gml.noaa.gov/webdata/ccgg/trends/co2/. The 1958 to 1974 part is the Keeling record from Scripps. NOAA flags 196 months as interpolated. Measurements moved to a nearby site between December 2022 and July 2023 because of the volcanic eruption, as documented in the file header. The notebook downloads the file if `data/` is empty.

## Methods

1. Seasonal naive with drift: the value one year earlier plus the average yearly growth over the last five years.
2. Harmonic regression: least squares with a quadratic trend and two annual harmonics.
3. Gaussian process on the raw series.
4. Gaussian process on the residuals of a quadratic trend fitted on the training window.

The Gaussian process kernel is the sum of a smooth long-term term, a yearly periodic term with period fixed at one year, a rational-quadratic term and short-term noise (Rasmussen and Williams, 2006, section 5.4.3). Hyperparameters maximise the log marginal likelihood (scikit-learn). Scores are RMSE by horizon band and the share of held-out months inside the 95% interval.

## Results

RMSE in ppm over 11 cut-offs and 36 forecast months each:

| Method | Months 1-12 | 13-24 | 25-36 | All 36 | Inside 95% interval |
|---|---|---|---|---|---|
| Seasonal naive + drift | 0.68 | 0.96 | 1.10 | 0.93 | no interval |
| Harmonic regression | 1.03 | 1.23 | 1.44 | 1.24 | 74% |
| GP, raw series | 0.47 | 0.81 | 1.05 | 0.81 | 93% |
| GP on quadratic residuals | 0.48 | 0.81 | 1.06 | 0.82 | 87% |

The raw-series Gaussian process beat seasonal naive in 9 of 11 cut-offs and harmonic regression in 8 of 11.

## Caveats

- The eleven forecast windows overlap and share one series, so they are not independent trials. Treat the ranking as descriptive, with no significance test.
- The global quadratic trend underpredicts recent growth (mean error -1.08 ppm), which makes the harmonic baseline weak. A local trend would likely do better.
- The harmonic intervals assume independent residuals, which monthly CO2 does not have.
- Hyperparameters were fitted by one optimiser run from a fixed starting point, without restarts.

## Files

- `mauna_loa_gp_forecast.ipynb`: the analysis with outputs
- `build.py`: builds the notebook, `cards.py`: draws the four cards, `mkposts.py`: post text
- `results_summary.csv`, `results_by_origin.csv`, `results_coverage.csv`, `forecast_errors_long.csv`
- `figures/`, `cards/`

Python 3.10, pandas, numpy, scipy, scikit-learn, matplotlib.
