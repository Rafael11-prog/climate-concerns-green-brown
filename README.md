# Do U.S. climate change concerns move European green-minus-brown returns?

**Paper:** [`paper/paper.pdf`](paper/paper.pdf) · **Video presentation:** *link to be added*

Semester project, Advanced Data Analytics, HEC Lausanne (Autumn 2026). Author: Rafael Machado Cerqueira.

## Question and answer

**Question.** When U.S. media report more concern about climate change than expected, do European "green" stocks (renewable power and equipment) beat European "brown" stocks (oil and gas, cement, steel, chemicals, airlines, coal-heavy power), either on the same day or on the next trading day? Concern is measured by the daily Media Climate Change Concerns index (MCCC) of Ardia et al. (2023). A *concern surprise* is the part of the index that an autoregressive model of its own past, with calendar adjustments, does not predict.

**Answer: no detectable effect.** In same-day regressions (2010–2025, Newey-West standard errors), a one-standard-deviation concern surprise moves the daily European green-minus-brown spread by 0.77 bps (t = 0.35), and the previous day's surprise by 0.05 bps (t = 0.02). The U.S. benchmark (ICLN − XLE) is also insignificant (−0.54 bps, t = −0.21). In next-day forecasts (expanding window, test years 2015–2025), adding the surprise to the controls lowers the out-of-sample R² from −0.199% to −0.275% (Clark-West t = −0.93, p = 0.82). A tuned random forest does no better than the OLS baseline (R²_OOS = −0.276%, Diebold-Mariano p = 0.999). The surprise adds nothing in any of the 406 leave-two-out versions of the spread. Long/short strategies driven by these forecasts gain before costs, but the gain comes from the spread's small first-order autocorrelation (about 0.07), not from the climate surprise, and most of it comes from 2020. Two extensions agree. Principal components of the 30 MCCC topics separate transition-risk from physical-risk news, but no component surprise forecasts the spread once multiple testing is accounted for. A Gaussian process regression ignores the surprise in every year (its ARD length scale stays above 10) and forecasts worse than OLS (R²_OOS = −4.53%, Diebold-Mariano p = 0.015).
*(Numbers from `results/regressions_main.csv`, `forecast_accuracy.csv`, `forecast_tests.csv`, `forecast_universe_check.csv`, `forecast_economic_value.csv`, `ext_pca_forecast.csv`, `ext_gp_forecast.csv`, `ext_gp_lengthscales.csv`.)*

## Repository structure

```
climate-concerns-green-brown/
├── code/
│   ├── 01_get_data.ipynb     download every raw series to data/raw/ (needs internet; not re-run for the paper)
│   ├── 02_clean.ipynb        units, currencies, trading calendars, returns, liquidity rule, portfolios,
│   │                         MCCC on trading days, controls -> data/processed/
│   ├── 03_model.ipynb        concern surprises, same-day regressions, diagnostics, robustness -> results/
│   ├── 04_forecast.ipynb     next-day forecasts: OLS baseline, tuned random forest, Clark-West and
│   │                         Diebold-Mariano tests, economic value, universe checks -> results/forecast_*
│   ├── 04b_extensions.ipynb  extensions: (A) PCA on the 30 MCCC topics (surprises, forecasts, same-day
│   │                         check); (B) Gaussian process forecasts -> results/ext_*
│   ├── 05_figures.ipynb      every figure (figures/) and LaTeX table (tables/) of the paper
│   └── helpers.py            shared paths and functions (portfolios, concern surprises, forecast tests)
├── data/
│   ├── raw/                  downloaded files (NOT in the repository, see "Data")
│   └── processed/            cleaned panels, surprises, daily forecasts (NOT in the repository, rebuilt by 02-04b)
├── results/                  small summary tables (CSV) and run logs (JSON); committed
├── figures/                  figures of the paper, PDF and PNG (supplementary/: figures not in the paper)
├── tables/                   tables of the paper, LaTeX (\input in the paper)
└── requirements.txt
```

Every modelling choice is a named parameter in the first code cell of each notebook and is written to a log (`data/processed/cleaning_log.json`, `results/model_log.json`, `results/forecast_log.json`, `results/extensions_log.json`).

## How to reproduce

**Environment.** Python ≥ 3.10. `requirements.txt` pins the exact package versions that produced the results (pandas 3.1.1, numpy 2.4.3, statsmodels 0.14.6, scikit-learn 1.9.1, scipy 1.17.1, matplotlib 3.10.8). The pipeline was run on a laptop (Python 3.14.3) and in the course's Nuvolos workspace (Python 3.12.12): the tables are identical and the results agree to within 1e-6.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt jupyter
```
**In Nuvolos.** The preinstalled pandas is too old for this code, so run `pip install -r requirements.txt` in the workspace first. pip will warn that the preinstalled `gpflow` and `nuvolos-odbc` expect other versions; neither is used by this project.

**Computing resources.** Everything runs in the course's Nuvolos workspace; no resource beyond it is needed (no GPU, no paid data, no other cloud service). After the download, notebooks 02 → 05 take about 10 minutes on a laptop and about 22 minutes in Nuvolos (1 CU), most of it in `04b_extensions` (the Gaussian process).

**Order.** Run each notebook top to bottom in a fresh kernel, from `code/`:

| Step | Notebook | Needs internet | Runtime (laptop) | Reads | Writes |
|---|---|---|---|---|---|
| 0 | `01_get_data` | **yes** | 1–3 min | — | `data/raw/` |
| 1 | `02_clean` | no | < 10 s | `data/raw/` | `data/processed/` |
| 2 | `03_model` | no | ≈ 30 s | `data/processed/` | `results/`, `data/processed/concern_shocks.csv` |
| 3 | `04_forecast` | no | ≈ 30 s | `data/processed/` | `results/forecast_*`, `data/processed/forecast*` |
| 4 | `04b_extensions` | no | ≈ 9–10 min (Gaussian process fits: 5 s to 2½ min per test year) | `data/processed/`, `results/*_log.json` | `results/ext_*`, `data/processed/ext_*` |
| 5 | `05_figures` | no | ≈ 10 s | `data/processed/`, `results/` | `figures/`, `tables/` |

Notebooks 02 → 05 take about 10 minutes in total on a laptop and about 22 minutes in Nuvolos (1 CU), with `04b_extensions` taking most of the time in both.

From the command line (the working directory is set to `code/` automatically):

```bash
for nb in 02_clean 03_model 04_forecast 04b_extensions 05_figures; do
  jupyter nbconvert --to notebook --execute --inplace code/$nb.ipynb
done
```

Seeds are fixed (`SEED = 42`). With the same raw files, a re-run reproduces every CSV in `results/` to within 1e-10. The only differences, of order 1e-16, come from the order in which the parallel random-forest trees are summed.

**The paper uses the raw files downloaded on 5 November 2026** (`data/raw/download_log.json`). `01_get_data` was not re-run afterwards: see the next section.

## Data

| Series | Source | Terms |
|---|---|---|
| Media Climate Change Concerns index, daily, 2025 vintage (aggregate, 4 clusters, 30 topics) | Sentometrics Research, https://sentometrics-research.com/download/mccc/ | Free for academic research; cite Ardia, Bluteau, Boudt and Inghelbrecht (2023, *Management Science*) |
| 29 European green and brown stocks, U.S. ETFs (ICLN, XLE, SPY), EUR exchange rates | Yahoo Finance via `yfinance` | Yahoo terms of use |
| VIX (`VIXCLS`), Brent (`DCOILBRENTEU`) | FRED, Federal Reserve Bank of St. Louis | Public |
| Fama-French 3 factors, U.S. and Europe, daily | Kenneth R. French Data Library | Free for research |

**Why the raw data are not in the repository.** The MCCC licence covers academic use and asks users to download it from its source. Yahoo Finance's terms do not allow redistribution of its price data. `data/raw/` and `data/processed/` (which is derived from the raw prices) are therefore listed in `.gitignore`. The repository contains the code that rebuilds them and the summary tables in `results/`, which contain no raw data.

**How to rebuild `data/raw/`.**

1. Install the environment above.
2. Run `code/01_get_data.ipynb` top to bottom. It downloads:
   * the MCCC file `mccc-2025-update-daily.csv.gz` → `data/raw/mccc_daily.csv`;
   * adjusted daily closes for the 29 stocks, 3 ETFs and 5 exchange rates from 1 January 2010 to 30 June 2025 → `prices_daily.csv`, plus each ticker's quote currency → `universe.csv`;
   * VIX and Brent from FRED → `fred_controls_daily.csv`;
   * the daily Fama-French 3 factors for the U.S. and Europe → `ff3_us_daily.csv`, `ff3_europe_daily.csv`;
   * a log of the download time and package versions → `download_log.json`.
3. Run `02_clean`, `03_model`, `04_forecast`, `04b_extensions` and `05_figures` as above.

A new download will not match the paper's files exactly. Yahoo recomputes adjusted prices as new dividends are paid, and data providers revise their series. Small differences in the results are therefore expected. The paper's numbers come from the 5 November 2026 download.

## Where each figure and table comes from

All figures and tables are drawn by `05_figures.ipynb` from saved files. No number is typed by hand. Figure files are numbered as in the paper. Figures that are not in the paper are in `figures/supplementary/`. Each `.tex` table is a bare `tabular` to `\input` inside the paper's `table` environment; Tables 3 and 5 start with a suggested caption as LaTeX comments.

| Paper | File | Built from | Produced by |
|---|---|---|---|
| Figure 1 | `figures/fig1_liquidity` | `zero_return_share_by_year.csv`, `liquidity_entry.csv` | 02_clean §5 |
| Figure 2 | `figures/fig2_cumulative_returns` | `panel_eu.csv`, `panel_us.csv` | 02_clean §6 |
| Figure 3 | `figures/fig3_mccc_index` | `mccc_eu_calendar_full.csv`, `concern_shocks.csv` | 02_clean §7, 03_model §2b |
| Figure 4 | `figures/fig4_forecast_cumulative_sse` | `forecast_cumulative_sse.csv` | 04_forecast §4 |
| Figure 5 | `figures/fig5_forecast_robustness` | `forecast_leave_two_out.csv`, `forecast_leave_one_out.csv`, `forecast_universe_check.csv`, `forecast_rf_partial_dependence.csv` | 04_forecast §6, §8 |
| Figure 6 | `figures/fig6_pca` | `ext_pca_variance.csv`, `ext_pca_loadings.csv` | 04b_extensions §3–4 |
| Figure 7 | `figures/fig7_gaussian_process` | `ext_gp_curve.csv`, `forecast_rf_partial_dependence.csv`, `ext_gp_lengthscales.csv` | 04b_extensions §12, §14; 04_forecast §6 |
| Table 1 | `tables/tab1_descriptive.tex` | `panel_eu.csv`, `panel_us.csv` | 02_clean |
| Table 2 | `tables/tab2_explanatory.tex` | `robustness.csv`, `longer_horizons.csv` | 03_model §6, §6b |
| Table 3 | `tables/tab3_forecast.tex` | `forecast_accuracy.csv`, `forecast_economic_value.csv`, `forecast_gap.csv`, `ext_gp_forecast.csv`, `ext_gp_economic_value.csv` (check without full-sample scaling: `forecast_gap_expanding_sd.csv`) | 04_forecast §4, §5, §7, §7b; 04b_extensions §11 |
| Table 4 | `tables/tab4_universe.tex` | `forecast_universe_check.csv`, `forecast_other_spreads.csv` | 04_forecast §8, §9 |
| Table 5 | `tables/tab5_pca.tex` | `ext_pca_forecast.csv` | 04b_extensions §7 |

Supplementary figures (`figures/supplementary/`, not in the paper):

| File | Content | Produced by |
|---|---|---|
| `sameday_coefficients` | same-day shock coefficients with 95% intervals | 03_model §4c, §6, §6b |
| `sameday_leave_one_out` | same-day model without each stock | 03_model §6 |
| `spread_largest_moves` | largest daily moves of the European spread | 02_clean |
| `forecast_strategies` | value of the forecast-driven strategies | 04_forecast §5 |
| `gp_interval_coverage` | coverage of the GP's 50% and 95% intervals by year | 04b_extensions §13 |

`.csv` files without a folder are in `results/` or `data/processed/`. The paper's forecasts are those of `04_forecast` and `04b_extensions`. Section 7 of `03_model` (same-day random forest, `results/sameday_*.csv`) is exploratory and is not drawn in the paper.

**Outputs of `04b_extensions`.** Part A (PCA): `results/ext_pca_variance.csv`, `ext_pca_loadings.csv`, `ext_pca_components.csv`, `ext_pca_expanding.csv`, `ext_pca_forecast.csv`, `ext_pca_sameday.csv`. Part B (Gaussian process): `results/ext_gp_forecast.csv`, `ext_gp_economic_value.csv`, `ext_gp_lengthscales.csv`, `ext_gp_coverage.csv`, `ext_gp_curve.csv`. Log: `results/extensions_log.json`. Daily series: `data/processed/ext_pca_surprises.csv`, `ext_gp_forecasts_daily.csv`, `ext_gp_strategy_returns.csv`.

## Use of AI

The code was drafted with Claude (Anthropic) and reviewed by the author. This is declared in the paper's appendix and repeated in the header of each notebook and of `helpers.py`.
