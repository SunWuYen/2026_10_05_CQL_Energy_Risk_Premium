"""Backtest of energy risk premia (cross-sectional style portfolios).

Reads data/processed/processed_data.csv (output of process_data.py) and writes
tables, returns and figures to outputs/<style>/.

Usage:
python src/run_backtest.py
python src/run_backtest.py --style csffm
python src/run_backtest.py --style csvol
python src/run_backtest.py --style all
python src/run_backtest.py --style csffm --robustness
python src/run_backtest.py --style csvol --robustness
python src/run_backtest.py --style all --robustness
"""
import argparse
import numpy as np
import pandas as pd

import config
import plots
from performance import summary_statistics
from portfolio import (
    StyleBase, StyleCSFFM, StyleCSVol, compute_return,
)
from process_data import POSITION_COLUMNS
from returns import compute_rolling_ret, fillna
from signals import build_style_signals


POSITION_MARKETS = {
    "CO": {"CO": 1.0, "CO1": 1.0},
    "CL": {"CL": 1.0, "CL1": 1.0, "CL2": 1.0},
    #"NG": {
    #    "NG": 1.0, "NG1": 0.25, "NG2": 0.25, "NG3": 0.25,
    #    "NG4": 1.0, "NG5": 1.0, "NG6": 0.25,
    #},
}

PRESSURE_POSITION_PAIRS = {
    "comm_long": "comm_short",
    "comm_short": "comm_long",
    "m_money_long": "m_money_short",
    "m_money_short": "m_money_long",
}


GROUP_MAP = {
    "Natural Gas": ["NG", "TZT"],
    "Ethanol": ["CUA"],
    "Propane": ["BAP"],
    "Coal": ["XA"],
    "Crude Oil": ["CL", "CO"],
    "Refined Products": ["QS", "HO", "XBW"],
}


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    df_data = pd.read_csv(config.PROCESSED_DATA_FILE, index_col=0)
    df_data.index = pd.to_datetime(df_data.index)
    df_data = df_data.sort_index()

    df_expiration = pd.read_excel(
        config.PRICE_EXPIRATION_FILE, sheet_name=1, header=0
    )
    return df_data, df_expiration


def align_co_position_dates(df_data: pd.DataFrame) -> pd.DataFrame:
    """Align unambiguous adjacent CO report dates to the later date."""
    columns = {
        market: [f"{market}_{suffix}" for suffix in POSITION_COLUMNS]
        for market in ("CO", "CO1")
    }
    present = {
        market: df_data[market_columns].notna().any(axis=1)
        for market, market_columns in columns.items()
    }
    unmatched = present["CO"] ^ present["CO1"]
    dates = df_data.index[unmatched]
    matches = []
    for earlier, later in zip(dates, dates[1:]):
        if (
            later - earlier == pd.Timedelta(days=1)
            and earlier.to_period("W-SUN") == later.to_period("W-SUN")
            and present["CO"].loc[earlier] != present["CO"].loc[later]
        ):
            matches.append((earlier, later))

    matched_dates = [date for match in matches for date in match]
    if len(matched_dates) != len(set(matched_dates)):
        raise ValueError("Ambiguous adjacent CO positioning report dates")

    if not matches:
        return df_data
    result = df_data.copy()
    for earlier, later in matches:
        market = "CO" if present["CO"].loc[earlier] else "CO1"
        result.loc[later, columns[market]] = df_data.loc[earlier, columns[market]]
        result.loc[earlier, columns[market]] = np.nan
    return result


def combine_position_markets(df_data: pd.DataFrame) -> pd.DataFrame:
    """Aggregate related markets in main-contract equivalents."""
    df_data = align_co_position_dates(df_data)
    result = df_data.copy()
    for ticker, markets in POSITION_MARKETS.items():
        for suffix in POSITION_COLUMNS:
            parts = []
            for market, multiplier in markets.items():
                position = df_data[f"{market}_{suffix}"]
                if suffix in PRESSURE_POSITION_PAIRS:
                    other = df_data[f"{market}_{PRESSURE_POSITION_PAIRS[suffix]}"]
                    position = position.where(other.notna())
                parts.append(position * multiplier)
            result[f"{ticker}_{suffix}"] = pd.concat(parts, axis=1).sum(
                axis=1, min_count=1
            )
    return result


def add_rolling_returns(
    df_data: pd.DataFrame, df_expiration: pd.DataFrame
) -> pd.DataFrame:
    """Add <ticker>_rolling_ret / _rolling_cum_ret / _rolling_vol columns."""
    # Add one business day after the last date
    next_business_date = df_data.index[-1] + pd.offsets.BDay(1)
    df_data.loc[next_business_date] = df_data.iloc[-1].copy(deep=True)

    price_cols = [f"{ticker}1 Comdty" for ticker in config.LIST_TICKERS]
    oi_cols = [
        f"{ticker}_open_interest"
        for ticker in config.LIST_TICKERS if ticker != "XBW"
    ]

    valid_index = (
        df_data[price_cols].notna().any(axis=1)
        | df_data[oi_cols].notna().any(axis=1)
    )
    df_data = df_data.loc[valid_index].copy()

    for ticker in config.LIST_TICKERS:
        idx_start, idx_end = fillna(ticker, df_data)
        print(ticker, idx_start, idx_end)
        compute_rolling_ret(
            ticker, df_data, df_expiration, idx_start, idx_end, False
        )
    return df_data.drop(index=next_business_date, errors="ignore")


def combine_xbw(df_data: pd.DataFrame) -> pd.DataFrame:
    """Merge HU (historical) and XB (recent) positioning into XBW columns."""
    df_data = df_data.copy()

    xb_data = df_data.loc[:, "XB_open_interest":"XB_nonrept_short"]
    hu_data = df_data.loc[:, "HU_open_interest":"HU_nonrept_short"]

    # Observations where both HU and XB are missing stay NaN
    both_missing = xb_data.isna() & hu_data.isna().values

    combined = xb_data.fillna(0.0) + hu_data.fillna(0.0).values
    combined = combined.mask(both_missing)

    df_data.loc[:, "XB_open_interest":"XB_nonrept_short"] = combined

    return df_data.rename(
        columns={
            col: col.replace("XB_", "XBW_", 1)
            for col in df_data.columns if col.startswith("XB_")
        }
    )


def drop_unused_columns(df_data: pd.DataFrame) -> pd.DataFrame:
    prefixes = (
        "CO1_", "CL1_", "CL2_", "HU_",
        "NG1_", "NG2_", "NG3_", "NG4_", "NG5_", "NG6_",
    )
    return df_data.drop(
        columns=[col for col in df_data.columns if col.startswith(prefixes)]
    )


def equal_weight_style(
    list_style: list[StyleBase], df_data: pd.DataFrame
) -> StyleBase:
    """Average normalized signals aligned by date and product to construct EWI."""

    if not list_style:
        raise ValueError("Cannot build EWI without any style portfolios.")

    style = type(list_style[0])("EWI")
    stacked_signals = np.stack(
        [
            s.normalized_signal.loc[df_data.index, config.LIST_TICKERS].to_numpy()
            for s in list_style
        ]
    )
    available_count = np.sum(
        ~np.isnan(stacked_signals), axis=0
    )
    average_signal = np.divide(
        np.nansum(stacked_signals, axis=0),
        available_count,
        out=np.full_like(stacked_signals[0], np.nan, dtype=float),
        where=available_count > 0,
    )
    style.normalized_signal = pd.DataFrame(
        average_signal,
        index=df_data.index,
        columns=config.LIST_TICKERS,
    )
    style.compute_weight()
    return style


def long_cua_short_ng_style(
    style_cls: type[StyleBase], df_data: pd.DataFrame
) -> StyleBase:
    """Build the CUA/NG pair using the selected portfolio normalization."""
    signal = pd.DataFrame(
        np.nan,
        index=df_data.index,
        columns=config.LIST_TICKERS,
    )
    signal["CUA"] = 1.0
    signal["NG"] = -1.0

    style = style_cls("Long CUA Short NG", signal=signal)
    style.normalize_signal(df_data=df_data)
    style.compute_weight()
    return style


def signals_by_product(
    list_style: list[StyleBase], df_data: pd.DataFrame, normalized: bool = False
) -> pd.DataFrame:
    """Return one style/date indexed table of raw or normalized signals."""
    signals = {}
    for style in list_style:
        signal = style.normalized_signal if normalized else style.signal
        if signal is None:
            signal = pd.DataFrame(
                np.nan, index=df_data.index, columns=config.LIST_TICKERS
            )
        signals[style.name] = signal
    return pd.concat(signals, names=["Style", "Date"])


def exclusion_ewi_styles(
    base_styles: list[StyleBase], df_data: pd.DataFrame
) -> dict[str, StyleBase]:
    """EWI portfolio for every scenario in config.ROBUSTNESS_SCENARIOS.

    The excluded tickers' raw signals are set to missing *before* the
    cross-sectional standardisation, so z-scores (and, for CSVol, the
    volatility scaling and gross normalisation) are recomputed over the
    remaining contracts. The input styles are not modified.
    """
    result = {}
    for label, excluded in config.ROBUSTNESS_SCENARIOS.items():
        unknown = set(excluded) - set(config.LIST_TICKERS)
        if unknown:
            raise ValueError(f"Unknown tickers in scenario {label}: {unknown}")
        scenario_styles = []
        for base in base_styles:
            signal = base.signal.copy()
            signal[excluded] = np.nan
            style = type(base)(base.name, signal=signal)
            style.normalize_signal(df_data=df_data)
            style.compute_weight()
            scenario_styles.append(style)
        ewi = equal_weight_style(scenario_styles, df_data)
        ewi.name = label
        result[label] = ewi
    return result


def robustness_table(
    base_styles: list[StyleBase], df_data: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Leave-some-out statistics for the EWI portfolio (Table 5).

    Returns (table, returns). The table has one row per scenario with
    full-sample statistics, sub-period Sharpe ratios and the largest absolute
    weight; returns holds the daily EWI log returns of every scenario.
    """
    scenarios = exclusion_ewi_styles(base_styles, df_data)
    df_ret, _, df_weight = compute_return(list(scenarios.values()), df_data)

    start = df_data.index[df_data.index >= config.PERIOD_START][1]
    returns = df_ret.loc[start:config.PERIOD_END, list(scenarios)]
    in_sample = df_weight.index.get_level_values("Date") >= start
    weights = df_weight.loc[in_sample]

    stats = summary_statistics(returns)
    table = pd.DataFrame(
        {
            "Sharpe (full)": stats.loc["Annualized Sharpe ratio"],
            "NW t-stat": stats.loc["Newey-West t-statistics"],
            "Mean (ann.)": stats.loc["Annualized Mean"],
            "Vol (ann.)": stats.loc["Annualized StDev"],
            "Max drawdown": stats.loc["Maximum drawdown"],
        }
    )
    for label, (first, last) in config.PERFORMANCE_SUBPERIODS.items():
        if label == "Full sample":
            continue
        sub_stats = summary_statistics(returns.loc[first:last])
        table[f"Sharpe {label}"] = sub_stats.loc["Annualized Sharpe ratio"]
    table["Largest weight"] = weights.abs().groupby(level="Style").max().max(
        axis=1
    )
    table.insert(
        0, "Contracts left",
        [
            len(config.LIST_TICKERS) - len(config.ROBUSTNESS_SCENARIOS[s])
            for s in table.index
        ],
    )
    return table.loc[list(scenarios)], returns


def main(
    style_cls: type[StyleBase] = StyleCSFFM, robustness: bool = False
) -> dict:
    style_names = {
        StyleCSFFM: "csffm",
        StyleCSVol: "csvol",
    }
    if style_cls not in style_names:
        raise ValueError(f"Unsupported style class: {style_cls.__name__}")

    style_name = style_names[style_cls]
    output_dir = config.OUTPUTS_DIR / style_name
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    df_data, df_expiration = load_data()
    df_data = combine_position_markets(df_data)
    df_data = add_rolling_returns(df_data, df_expiration)

    period_start_plus_one = df_data.index[
        df_data.index >= config.PERIOD_START
    ][1]
    
    df_data = drop_unused_columns(combine_xbw(df_data))

    # Table 2 Panel A
    cols = [f"{ticker}_rolling_ret" for ticker in config.LIST_TICKERS]
    table2_panel_a = summary_statistics(
        df_data.loc[
            period_start_plus_one:config.PERIOD_END, cols
        ].rename(
            columns={
                f"{ticker}_rolling_ret": ticker
                for ticker in config.LIST_TICKERS
            }
        )
    )
    table2_panel_a.to_csv(output_dir / "Table2_PanelA.csv")

    # Style signals
    list_style = build_style_signals(df_data, style_cls)

    # Table 2 Panel B
    table2_panel_b = pd.DataFrame(
        {
            s.name: s.signal.loc[
                config.PERIOD_START:config.PERIOD_END, :
            ].mean().values
            for s in list_style
        },
        index=config.LIST_TICKERS,
    ).T
    table2_panel_b.to_csv(output_dir / "Table2_PanelB.csv")

    # Normalize signals, compute weights, add EWI
    for style in list_style:
        style.normalize_signal(df_data=df_data)
        style.compute_weight()
    list_style.append(equal_weight_style(list_style, df_data))

    # Keep the pair outside list_style so it is not included in EWI.
    df_ret, df_ret_by_product, df_weight_by_product = compute_return(
        list_style, df_data
    )
    df_signal_by_product = signals_by_product(list_style, df_data)
    df_normalized_signal_by_product = signals_by_product(
        list_style, df_data, normalized=True
    )
    pair_style = long_cua_short_ng_style(style_cls, df_data)
    pair_ret, _, _ = compute_return([pair_style], df_data)
    pair_name = pair_style.name
    pair_returns = pair_ret[pair_name]

    # Returns and Table 3
    df_table3_returns = df_ret.loc[
        period_start_plus_one:config.PERIOD_END
    ].copy()
    df_table3_returns[pair_name] = pair_returns.reindex(
        df_table3_returns.index
    )
    table3_periods = {
        label: df_table3_returns.loc[start:end]
        for label, (start, end) in config.PERFORMANCE_SUBPERIODS.items()
    }
    table3_stats = {
        name: summary_statistics(period_returns)
        for name, period_returns in table3_periods.items()
    }
    with pd.ExcelWriter(output_dir / "Table3.xlsx") as writer:
        for sheet_name, statistics in table3_stats.items():
            statistics.to_excel(writer, sheet_name=sheet_name)

    table4_corr = pd.DataFrame.from_dict(
        {
            period_name: period_returns.drop(columns="EWI").corrwith(
                period_returns["EWI"]
            )
            for period_name, period_returns in table3_periods.items()
        },
        orient="index",
    )
    table4_corr.index.name = "Period"
    table4_corr.to_excel(output_dir / "Table4.xlsx")

    df_ret.to_csv(output_dir / "ret.csv")
    df_ret_by_product.to_csv(output_dir / "ret_by_product.csv")
    df_weight_by_product.to_csv(output_dir / "weight_by_product.csv")
    df_signal_by_product.to_csv(output_dir / "signal_by_product.csv")
    df_normalized_signal_by_product.to_csv(
        output_dir / "normalized_signal_by_product.csv"
    )

    # Leave-some-out robustness (optional): outputs/<style>/Table5.xlsx
    df_robustness = None
    if robustness:
        df_robustness, df_robustness_ret = robustness_table(
            list_style[:-1], df_data   # the seven styles, without EWI
        )
        df_robustness.to_excel(output_dir / "Table5.xlsx")
        df_robustness_ret.to_csv(output_dir / "robustness_ret.csv")

    # Figures
    plots.plot_cumulative_returns(
        df_ret,
        benchmark="EWI",
        title=f"Cumulative Log Returns Over Time",
        save_path=figures_dir / f"cumulative_returns_{style_name}.png",
        show=False,
    )
    plots.plot_style_decomposition(
        df_ret_by_product,
        title=f"Cumulative Product-level Contributions for EWI",
        save_path=figures_dir / f"ewi_product_contributions_{style_name}.png",
        show=False,
    )
    plots.plot_grouped_contribution(
        df_ret_by_product,
        group_map=GROUP_MAP,
        title=f"Cumulative Grouped Contributions for EWI",
        save_path=figures_dir / f"ewi_grouped_contributions_{style_name}.png",
        show=False,
    )

    return {
        "style": style_name,
        "output_dir": output_dir,
        "df_data": df_data,
        "list_style": list_style,
        "df_ret": df_ret,
        "df_ret_by_product": df_ret_by_product,
        "df_weight_by_product": df_weight_by_product,
        "df_signal_by_product": df_signal_by_product,
        "df_normalized_signal_by_product": df_normalized_signal_by_product,
        "df_robustness": df_robustness,
    }


def cli(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Run energy risk premium backtests.")
    parser.add_argument(
        "--style",
        choices=("csffm", "csvol", "all"),
        help="Portfolio construction style to run (default: all).",
    )
    parser.add_argument(
        "--robustness",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run leave-some-out EWI scenarios; enabled by default only "
             "when --style is omitted.",
    )
    args = parser.parse_args(argv)
    robustness = (
        args.robustness if args.robustness is not None else args.style is None
    )

    selected_styles = {
        "csffm": (StyleCSFFM,),
        "csvol": (StyleCSVol,),
        "all": (StyleCSFFM, StyleCSVol),
    }[args.style or "all"]
    return {
        style.__name__: main(style, robustness=robustness)
        for style in selected_styles
    }


if __name__ == "__main__":
    results = cli()
