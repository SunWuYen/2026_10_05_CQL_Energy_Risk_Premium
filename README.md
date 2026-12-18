# Energy Risk Premium

Research project on risk premia in energy futures, using signals including
hedging pressure from CFTC/ICE Commitments of Traders data. Current work focuses
on cross-sectional portfolio construction and strategy returns.

## Current scope

The current backtest supports the `csffm` and `csvol` cross-sectional portfolio
constructions. Time-series portfolio construction is not being worked on at
this stage; the project description and current backtest outputs should not be
read as indicating that it is implemented.

## Pipeline

| Module | Script | Status | Output |
|---|---|---|---|
| 1. Process data | `src/process_data.py` | Implemented; needs local market files and CFTC API access | `data/processed/` |
| 2. Cross-sectional backtest | `src/run_backtest.py` (uses `returns.py`, `signals.py`, `portfolio.py`, `performance.py`) | Implemented: CSFFM and CSVOL; leave-some-out is optional | `outputs/<style>/` |
| 3. Plots | `src/plots.py` (called from `run_backtest.py`) | Partial: returns and contribution plots; no dynamic allocation plot | `outputs/<style>/figures/` |

`src/config.py` holds all paths (relative to the project root), so scripts can be run from anywhere.

## Folder layout

```
src/          code
data/raw/     Bloomberg price/expiration workbook, ICE COTHistYYYY.csv
data/processed/  output of module 1
outputs/      tables and figures
```

Data, references, outputs, working documents and archived code are kept locally
and ignored by Git. Some are licensed (Bloomberg, ICE), copyrighted (papers)
or regenerable.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data inputs

Place these in `data/raw/`:

- `20261130_energy_futures_price_and_expiration.xlsx`: Bloomberg prices
  (sheet 0), expiration dates (sheet 1), volume (sheet 2).
- `COTHistYYYY.csv`: ICE Futures Europe COT history from <https://www.ice.com/report/122>. Years are detected automatically from the files present.

CFTC legacy and disaggregated COT data are downloaded at run time from the
CFTC public reporting API (Socrata), so processing requires an internet
connection. The API extracts are also saved under `data/processed/` as
snapshots because the public source can be revised. `process_data.py` currently
downloads fresh API data on each run; it does not reuse those saved snapshots.

The November 2026 workbook's price and volume sheets both extend through
November 30.

The backtest universe includes 10 energy and commodity futures contracts:
- **CO** (Brent Crude), **CL** (WTI Crude), **QS** (Low Sulphur Gasoil)
- **HO** (NY Harbor ULSD, formerly Heating Oil), **XBW** (RBOB Gasoline;
  Bloomberg's historical HU-to-XB continuous series)
- **NG** (Natural Gas), **CUA** (Ethanol), **BAP** (Propane)
- **TZT** (Dutch TTF Natural Gas), **XA** (API2 Coal)

For positioning signals, CO aggregates ICE Brent (CO) with the NYMEX Brent
look-alike, and CL aggregates NYMEX WTI (CL), ICE WTI and the
NYMEX WTI financial contract, with each market included at a 1:1
multiplier. NG positioning is not aggregated with other look-alike contracts.
For XBW, legacy COT positions for HU and XB are added when both are available,
and otherwise the available value is used. XBW disaggregated positioning comes
from XB only; its prices and volume come from the workbook's XBW series.
TZT and XA have no COT positioning in this pipeline, so they do not have
hedging-pressure or speculative-pressure signals.

## Portfolio methodology

The backtest reports January 2011 through November 2026. It builds seven
signals: term structure, commercial hedging pressure, managed-money
speculative pressure, momentum, value, liquidity, and skewness. Signals are
standardized across the available contracts at each date. The two positioning
signals are unavailable for TTF and API2 coal, leaving five signals for those
contracts and seven for the other eight once their inputs are available.

`csffm` is the FFM-style construction: each individual signal's standardized
values are normalized to unit gross exposure. EWI averages the available
standardized signals (cross-sectional z-scores, before unit-gross
normalization) by contract, then normalizes the combined portfolio to unit
gross exposure. `csvol` divides each standardized signal by that contract's
exponentially weighted volatility before unit-gross normalization. Volatility
uses a daily decay of `60/61` (about a 42-trading-day half-life) and is
unavailable until 63 valid daily returns are observed. 

## Paper tables and figures

The paper's numbering differs from some pipeline filenames:

| Paper item | Pipeline output |
|---|---|
| Table 2 | `csffm/Table2_PanelA.csv` and `csffm/Table2_PanelB.csv` |
| Table 3 and Table 3a | `csffm/Table3.xlsx` |
| Table 4 and Table 4a | `csvol/Table3.xlsx` |
| Table 5 | `Table5.xlsx` in each style folder (with `--robustness`) |
| Figure 1 | `csffm/figures/cumulative_returns_csffm.csv` and `.png` |
| Figure 2 | `csffm/figures/ewi_grouped_contributions_csffm.csv` and `.png` |
| Figure 3 | EWI rows in `csffm/weight_by_product.csv` |
| Figure 4 | `csvol/figures/ewi_grouped_contributions_csvol.csv` and `.png` |

## Run

```bash
python src/process_data.py
```

Writes `processed_data.csv`, `cftc_cot.csv` and `cftc_dcot.csv` to `data/processed/`.

```bash
python src/run_backtest.py
python src/run_backtest.py --style csffm
python src/run_backtest.py --style csvol
python src/run_backtest.py --style all
python src/run_backtest.py --style all --robustness
```

Reads `data/processed/processed_data.csv` and writes `Table2_PanelA.csv`,
`Table2_PanelB.csv`, `Table3.xlsx`, `Table4.xlsx`, `ret.csv`,
`ret_by_product.csv`, `weight_by_product.csv`, `signal_by_product.csv`,
`normalized_signal_by_product.csv` and figures to the selected style's folder:
`outputs/csffm/` or `outputs/csvol/`.
Figures are saved as PNG files at 300 DPI.
Each figure also has a same-named CSV in its `figures/` folder containing the
date-indexed data plotted in that figure. The automated plots are cumulative
strategy returns, EWI product contributions, and EWI grouped contributions by
commodity type (Natural Gas, Ethanol, Propane, Coal, Crude Oil, and Refined
Products).
Running without `--style` (or using `--style all`) runs both styles, each
in its own folder. Select a style to run it alone.
`Table2_PanelA.csv` contains contract return statistics; `Table2_PanelB.csv`
contains the mean raw signal by strategy and contract. `Table3.xlsx` reports
strategy performance for the full sample and two subperiods, including EWI
and Long CUA Short NG. `Table4.xlsx` reports each strategy's return
correlation with EWI over those periods.
CSVOL (`--style csvol`) uses the inverse-volatility scaling described above;
unlike CSFFM's individual signal portfolios, it does not enforce zero net
exposure.
Add `--robustness` to run a leave-some-out analysis for the EWI portfolio.
For each configured scenario, excluded products are removed from each
strategy's cross-section before signals are standardized; the strategy signals
and EWI weights are then recomputed over the remaining products. Scenarios
currently remove NG, TZT, CUA, or XA individually; remove `(TZT, NG)`,
`(TZT, NG, CUA)`, or `(TZT, NG, CUA, XA)`; or use the petro-only universe by
also removing BAP. The `Base` scenario keeps the full 10-product universe.
This optional run writes `Table5.xlsx` (contracts left, full-sample
annualized mean and volatility, Sharpe ratio, Newey-West t-statistic, maximum
drawdown, Sharpe ratios through March 2019, from April 2019 onward, and from
January 2024 onward, plus largest absolute weight) and
`robustness_ret.csv` (daily EWI log returns) in each selected style's output
folder. It is not run by default.
The product-level files have style and date index columns followed by product
columns. The signal files contain same-day raw and standardized signals
(volatility-scaled for CSVOL), respectively; these are not the final weights.
EWI has no raw signal, so its raw entries are missing. The weight
file contains the prior month-end weights actually applied to each day's
return, with zeros outside the backtest calculation period. Like the product
return file, these files include EWI but not the separately reported CUA/NG pair.
The static Long CUA Short NG portfolio uses +0.5/-0.5 weights under CSFFM;
CSVOL scales those signals by rolling volatility before unit-gross
normalization.
Tickers, contract multipliers and the sample period are set in `src/config.py`.

The backtest applies month-end weights starting on the following observation,
using the daily sum of weight times contract log return. This is the project's
strategy-return convention, not an exact account-level P&L: compounding a
weighted sum of log returns does not generally equal the P&L of a rebalanced
long-short futures portfolio, especially when contract returns are large.
Missing product returns contribute zero to the portfolio return. Positioning
signals use a fixed three-observation release lag; this does not account for
delayed COT releases in holiday weeks. The signals use logarithms of prices,
which are undefined for nonpositive prices; the affected observations are
excluded from the relevant rolling calculation.
