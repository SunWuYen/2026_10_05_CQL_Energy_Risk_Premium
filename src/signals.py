"""Build raw, date-indexed signals with one column per configured product.

Look-back windows count dataframe rows, not non-missing observations. After
the initial warm-up, rolling calculations may use fewer observations than the
window length when inputs are missing.
"""

import warnings

import numpy as np
import pandas as pd

import config
from portfolio import StyleBase

WINDOW = config.SIGNAL_WINDOW
LIQUIDITY_WINDOW = config.LIQUIDITY_WINDOW
VALUE_LAG = config.VALUE_LAG
COT_LAG = config.COT_RELEASE_LAG


def _first_valid_position(df_data: pd.DataFrame, columns: list[str]) -> int:
    """Find the first row with all columns present, or the final row if none."""
    valid = df_data[columns].notnull().all(axis=1).values
    return int(valid.argmax()) if valid.any() else len(valid) - 1

def _finalize(
    df: pd.DataFrame,
    df_data: pd.DataFrame,
    ticker: str,
    start_pos: int,
    window: int,
) -> None:
    """Blank the initial window of rows after the first available input."""
    df.loc[df_data.index[:start_pos + window - 1], ticker] = np.nan

def _empty_signal(df_data: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        np.nan, index=df_data.index, columns=config.LIST_TICKERS
    )

def term_structure(df_data: pd.DataFrame) -> pd.DataFrame:
    """Average log(M1 / M2) over the signal window, excluding nonpositive prices."""
    df = _empty_signal(df_data)
    for ticker in config.LIST_TICKERS:
        pos = _first_valid_position(df_data, [f"{ticker}1 Comdty",f"{ticker}2 Comdty"])
        contract_ratio = (
            df_data[ticker + "1 Comdty"] / df_data[ticker + "2 Comdty"]
        ).where(
            (df_data[ticker + "1 Comdty"] > 0)
            & (df_data[ticker + "2 Comdty"] > 0)
        )
        df[ticker] = np.log(contract_ratio).rolling(
            window=WINDOW, min_periods=1
        ).mean()
        _finalize(df, df_data, ticker, pos, WINDOW)
    return df

def hedging_pressure(df_data: pd.DataFrame) -> pd.DataFrame:
    """Average commercial (short - long) / (short + long), then lag the result.

    The lag is measured in dataframe rows and approximates the COT release
    delay; it does not account for delayed releases.
    """
    df = _empty_signal(df_data)
    for ticker in config.LIST_TICKERS:
        pos = _first_valid_position(df_data, [f"{ticker}_comm_short",f"{ticker}_comm_long"])
        df[ticker] = (
            (df_data[f"{ticker}_comm_short"] - df_data[f"{ticker}_comm_long"])
            / (df_data[f"{ticker}_comm_short"] + df_data[f"{ticker}_comm_long"])
        ).rolling(window=WINDOW, min_periods=1).mean()
        df[ticker] = df[ticker].shift(COT_LAG)
        _finalize(df, df_data, ticker, pos+COT_LAG, WINDOW)
    return df

def speculative_pressure(df_data: pd.DataFrame) -> pd.DataFrame:
    """Average managed-money (long - short) / (long + short), then lag it.

    The lag is measured in dataframe rows and approximates the COT release
    delay; it does not account for delayed releases.
    """
    df = _empty_signal(df_data)
    for ticker in config.LIST_TICKERS:
        pos = _first_valid_position(df_data, [f"{ticker}_m_money_long",f"{ticker}_m_money_short"])
        df[ticker] = (
            (df_data[f"{ticker}_m_money_long"] - df_data[f"{ticker}_m_money_short"])
            / (df_data[f"{ticker}_m_money_long"] + df_data[f"{ticker}_m_money_short"])
        ).rolling(window=WINDOW, min_periods=1).mean()
        df[ticker] = df[ticker].shift(COT_LAG)
        _finalize(df, df_data, ticker, pos+COT_LAG, WINDOW)
    return df

def momentum(df_data: pd.DataFrame) -> pd.DataFrame:
    """Sum each product's rolling-contract log returns over the signal window."""
    df = _empty_signal(df_data)
    for ticker in config.LIST_TICKERS:
        pos = _first_valid_position(df_data, [f"{ticker}_rolling_ret"])
        df[ticker] = (
            df_data[f"{ticker}_rolling_ret"]
            .rolling(window=WINDOW, min_periods=1).sum()
        )
        _finalize(df, df_data, ticker, pos, WINDOW)
    return df

def value(df_data: pd.DataFrame) -> pd.DataFrame:
    """Compare a lagged rolling M2 price mean with the current M2 price.

    The signal is log(lagged mean / current price); both must be positive.
    The resulting signal is forward-filled, including across missing prices.
    """
    df = _empty_signal(df_data)
    for ticker in config.LIST_TICKERS:
        pos = _first_valid_position(df_data, [f"{ticker}2 Comdty"])
        df[ticker] = (
            df_data[f"{ticker}2 Comdty"]
            .rolling(window=WINDOW, min_periods=1).mean()
        )
        _finalize(df, df_data, ticker, pos, WINDOW)
        value_ratio = (
            df[ticker].shift(VALUE_LAG) / df_data[f"{ticker}2 Comdty"]
        ).where(
            (df[ticker].shift(VALUE_LAG) > 0)
            & (df_data[f"{ticker}2 Comdty"] > 0)
        )
        df[ticker] = np.log(value_ratio).ffill()
    return df

def liquidity(df_data: pd.DataFrame) -> pd.DataFrame:
    """Calculate negative Amivest liquidity from matched daily observations.

    Divide the rolling sum of M2 price times volume and contract multiplier
    by the rolling sum of absolute product returns, then multiply by -1e-12.
    A zero return sum can produce an infinite signal.
    """
    if len(config.LIST_TICKERS) != len(config.LIST_MULTIPLES):
        warnings.warn(
            "LIST_TICKERS and LIST_MULTIPLES have different lengths; "
            "liquidity signals will be calculated only for paired entries.",
            UserWarning,
            stacklevel=2,
        )
    df = _empty_signal(df_data)
    for product, multiple in zip(config.LIST_TICKERS, config.LIST_MULTIPLES):
        pos = _first_valid_position(
            df_data, [f"{product}2 Comdty", f"{product} volume"]
        )
        # Same-day mask so numerator and denominator cover identical days
        mask = (
            df_data[f"{product}_rolling_ret"].notna()
            & df_data[f"{product}2 Comdty"].notna()
            & df_data[f"{product} volume"].notna()
        )
        dollar_volume = (
            multiple
            * df_data[f"{product}2 Comdty"]
            * df_data[f"{product} volume"]
        ).where(mask)
        abs_ret = df_data[f"{product}_rolling_ret"].abs().where(mask)

        # Amivest = sum(dollar volume) / sum(|return|) over the window;
        # the signal is -Amivest (long the least liquid).
        roll = lambda s: s.rolling(window=LIQUIDITY_WINDOW, min_periods=1).sum()
        amivest = roll(dollar_volume) / roll(abs_ret)
        df[product] = -amivest * 10**-12
        _finalize(df, df_data, product, pos, LIQUIDITY_WINDOW)
    return df

def skewness(df_data: pd.DataFrame) -> pd.DataFrame:
    """Calculate negative rolling sample skewness of product log returns."""
    df = _empty_signal(df_data)
    for ticker in config.LIST_TICKERS:
        pos = _first_valid_position(df_data, [f"{ticker}_rolling_ret"])
        df[ticker] = -(
            df_data[f"{ticker}_rolling_ret"]
            .rolling(window=WINDOW, min_periods=1).skew()
        )
        _finalize(df, df_data, ticker, pos, WINDOW)
    return df

def build_style_signals(
    df_data: pd.DataFrame, style_cls: type[StyleBase]
) -> list[StyleBase]:
    """Wrap the seven raw signals in the given style class, in reporting order.

    The resulting styles still need normalization and weight calculation.
    """
    return [
        style_cls("TS", signal=term_structure(df_data)),
        style_cls("HP_COM", signal=hedging_pressure(df_data)),
        style_cls("SP_MM", signal=speculative_pressure(df_data)),
        style_cls("Mom", signal=momentum(df_data)),
        style_cls("Value", signal=value(df_data)),
        style_cls("Liquidity", signal=liquidity(df_data)),
        style_cls("Skewness", signal=skewness(df_data)),
    ]
