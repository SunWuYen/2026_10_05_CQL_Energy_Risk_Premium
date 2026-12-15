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
| 1. Process data | `src/process_data.py` | done | `data/processed/` |
| 2. Cross-sectional backtest (signals, portfolios, returns, tables) | `src/run_backtest.py` (uses `returns.py`, `signals.py`, `portfolio.py`, `performance.py`) | done | `outputs/<style>/` |
| 3. Plots | `src/plots.py` (called from `run_backtest.py`) | basic | `outputs/<style>/figures/` |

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
connection. The API extracts are also saved under `data/processed/`; retain
those files with the processed dataset when you need to reproduce a run, since
the public source can be revised.

The November 2026 workbook's price and volume sheets both extend through
November 30.

The backtest universe includes 10 energy and commodity futures contracts:
- **CO** (Brent Crude), **CL** (WTI Crude), **QS** (Gasoil)
- **HO** (Heating Oil), **XBW** (Refined Products - combines HU and XB)
- **NG** (Natural Gas), **CUA** (Ethanol), **BAP** (Propane)
- **TZT** (Dutch TTF Natural Gas), **XA** (Coal)

Positioning for CO, CL and NG is not aggregated with the related markets
CO1, CL1-2 and NG1-6; those columns are dropped before signals are built.
For XBW, legacy COT positions for HU and XB are added when both are available,
and otherwise the available value is used. XBW disaggregated positioning comes
from XB only; its prices and volume come from the workbook's XBW series.
TZT and XA have no COT positioning in this pipeline, so they do not have
hedging-pressure or speculative-pressure signals.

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
```

Reads `data/processed/processed_data.csv` and writes `Table2_PanelA.csv`,
`Table2_PanelB.csv`, `Table3.xlsx`, `Table4.xlsx`, `ret.csv`,
`ret_by_product.csv`, `weight_by_product.csv`, `signal_by_product.csv`,
`normalized_signal_by_product.csv` and figures to the selected style's folder:
`outputs/csffm/` or `outputs/csvol/`.
Figures are saved as PNG files at 300 DPI.
Each figure also has a same-named CSV in its `figures/` folder containing the
date-indexed data plotted in that figure. Product contributions are also
grouped by commodity type (Natural Gas, Ethanol, Propane, Coal, Crude Oil,
and Refined Products) for sectoral analysis.
Running without `--style` (or using `--style all`) runs both styles, each
in its own folder. Select a style to run it alone.
CSVOL (`--style csvol`) divides the CSFFM cross-sectional z-score by the
product's exponentially weighted rolling volatility, then normalizes weights
to unit gross exposure. Unlike CSFFM, CSVOL weights need not sum to zero.
The product-level files have style and date index columns followed by product
columns. The signal files contain same-day raw and standardized signals
(volatility-scaled for CSVOL), respectively; these are not the final weights.
EWI has no raw signal, so its raw entries are missing. The weight
file contains the prior month-end weights actually applied to each day's
return, with zeros outside the backtest calculation period. Like the product
return file, these files include EWI but not the separately reported CUA/NG pair.
`Table3.xlsx` contains full-sample statistics and separate statistics for
the sample through March 2019 and April 2019 onward, including a separate
Long CUA Short NG portfolio. Its CSFFM weights are +0.5/-0.5. CSVOL uses
z-scores divided by rolling volatility, normalized to unit gross exposure.
`Table4.xlsx` reports each strategy's daily return correlation with EWI,
including the CUA/NG portfolio, for the same sample periods.
Tickers, contract multipliers and the sample period are set in `src/config.py`.

The backtest applies month-end weights starting on the following observation,
using daily weighted log returns. Missing product returns contribute zero to
the portfolio return. Positioning signals use a fixed three-observation release
lag; this does not account for delayed COT releases in holiday weeks. The
signals use logarithms of prices, which are undefined for nonpositive prices;
the affected observations are excluded from the relevant rolling calculation.
