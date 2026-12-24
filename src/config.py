from datetime import date, timedelta
from pathlib import Path

# Project root is the parent of src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW = DATA_DIR / "raw"
DATA_PROCESSED = DATA_DIR / "processed"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

# Raw input files
PRICE_EXPIRATION_FILE = DATA_RAW / "20261130_energy_futures_price_and_expiration.xlsx"

# Processed files (output of process_data.py)
PROCESSED_DATA_FILE = DATA_PROCESSED / "processed_data.csv"
CFTC_COT_FILE = DATA_PROCESSED / "cftc_cot.csv"
CFTC_DCOT_FILE = DATA_PROCESSED / "cftc_dcot.csv"

# Backtest universe: tickers and their contract multipliers (same order)
LIST_TICKERS = ["CO", "CL", "QS", "HO", "XBW", "NG", "CUA", "BAP", "TZT", "XA"]
LIST_MULTIPLES = [1000, 1000, 100, 42000, 42000, 10000, 42000, 42000, 730, 1000]

PERIOD_START = "2011-01-01"
PERIOD_END = "2026-11-30"
ANNUALIZATION = 252

# Performance periods shared by the backtest, turnover and robustness analysis.
SUBPERIOD_START = "2019-04-01"
SUBPERIOD_PREVIOUS_END = (date.fromisoformat(SUBPERIOD_START) - timedelta(days=1)).isoformat()


def _period_label(start: str, end: str) -> str:
    return f"{date.fromisoformat(start):%b %Y}-{date.fromisoformat(end):%b %Y}"


PERFORMANCE_SUBPERIODS = {
    "Full sample": (PERIOD_START, PERIOD_END),
    _period_label(PERIOD_START, SUBPERIOD_PREVIOUS_END): (PERIOD_START, SUBPERIOD_PREVIOUS_END),
    _period_label(SUBPERIOD_START, PERIOD_END): (SUBPERIOD_START, PERIOD_END),
}

# Turnover analysis (src/turnover.py). TC values are costs in bp.
# 6.7 bp and 20 bp follow the two transaction-cost cases reported by
# Fernandez-Perez, Fuertes and Miffre (2021), based on Marshall et al. (2012).
DEFAULT_TC_BP = (6.7, 20.0)

# Signal look-back windows (trading days)
SIGNAL_WINDOW = 252
LIQUIDITY_WINDOW = 42
VALUE_LAG = int(4.5 * 252)

# COT reports are as of Tuesday but released Friday: lag positioning
# signals by 3 trading-day rows to avoid look-ahead
COT_RELEASE_LAG = 3

# Leave-some-out robustness (run_backtest.py).
# Scenario label -> tickers removed from the cross-section before the signals
# are standardised, so z-scores and weights are recomputed over the rest.
ROBUSTNESS_SCENARIOS = {
    "Base": [],
    "Drop NG": ["NG"],
    "Drop TZT": ["TZT"],
    "Drop CUA": ["CUA"],
    "Drop XA": ["XA"],
    "Drop natgas (TZT+NG)": ["TZT", "NG"],
    "Drop natgas+CUA": ["TZT", "NG", "CUA"],
    "Drop natgas+CUA+coal": ["TZT", "NG", "CUA", "XA"],
    "Petro only (drop natgas+CUA+coal+propane)": ["TZT", "NG", "CUA", "XA", "BAP"],
}
