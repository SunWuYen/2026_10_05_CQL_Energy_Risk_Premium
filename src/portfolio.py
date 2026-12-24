import numpy as np
import pandas as pd

import config


class StyleBase:
    """Hold a style's raw signals, normalized signals, and product weights.

    Each populated table is indexed by date with one column per product.
    Subclasses define how raw signals are normalized.
    """

    def __init__(self, name=None, signal=None):
        self.name = name
        self.signal = signal
        self.normalized_signal = None
        self.weight = None

    def normalize_signal(self, df_data=None):
        """Normalize the raw signal; implemented by each portfolio style."""
        raise NotImplementedError

    def compute_weight(self):
        """Scale each date's normalized signals to unit gross exposure.

        Missing signals become zero weights. If all signals are missing or
        their absolute sum is zero, all weights for that date are zero.
        """
        denominator = self.normalized_signal.abs().sum(axis=1)

        self.weight = self.normalized_signal.div(
            denominator.replace(0, np.nan),
            axis=0,
        ).fillna(0.0)


class StyleCSFFM(StyleBase):
    """Standardize each date's signals across the available products."""

    def normalize_signal(self, df_data=None):
        """Compute cross-sectional z-scores using the sample standard deviation.

        Missing signals are excluded; zero or undefined standard deviations
        yield missing normalized signals.
        """
        mean = self.signal.mean(axis=1)
        std = self.signal.std(axis=1)

        self.normalized_signal = (
            self.signal.sub(mean, axis=0)
            .div(std.replace(0, np.nan), axis=0)
        )


class StyleCSVol(StyleCSFFM):
    """Cross-sectional z-scores scaled by inverse rolling volatility."""

    def normalize_signal(self, df_data: pd.DataFrame):
        """Divide z-scores by each product's corresponding rolling volatility.

        Zero or missing volatility yields a missing normalized signal. Unlike
        unscaled z-scores, the result need not have zero net exposure.
        """
        super().normalize_signal()
        df_vol = df_data.loc[
            self.signal.index,
            [f"{ticker}_rolling_vol" for ticker in self.signal.columns]
        ].copy()
        df_vol.columns = self.signal.columns
        self.normalized_signal = self.normalized_signal.div(
            df_vol.replace(0, np.nan)
        )


def compute_return(
    list_style,
    df_data,
):
    """Calculate daily style returns, product contributions, and weights.

    list_style contains styles with computed, date-indexed weight tables.
    Weights are selected by product name in config.LIST_TICKERS order; missing
    product columns raise KeyError. df_data must have a sorted DatetimeIndex,
    the corresponding product rolling-return columns, a month-end observation
    on or before PERIOD_START, and at least two observations on or after it.

    The initial weights come from the last available month-end on or before
    PERIOD_START. Later month-end weights apply starting with the following
    observation. Returns are calculated from the second observation on or
    after PERIOD_START through PERIOD_END as the sum of weight times product
    log return. Missing product returns contribute zero to the style total;
    this is a log-return convention rather than exact account-level P&L.

    Return three tables over the full input index: style returns with one
    column per style, and product returns and weights indexed by (Style, Date)
    with one column per product. Rows outside the calculation period are zero;
    individual product contributions may be missing within the period.
    """

    cols = [
        f"{product}_rolling_ret"
        for product in config.LIST_TICKERS
    ]

    period_start_plus_one = df_data.index[
        df_data.index >= config.PERIOD_START
    ][1]

    list_name = [
        style.name
        for style in list_style
    ]

    month_end_dates = (
        df_data.index
        .to_series()
        .groupby(df_data.index.to_period("M"))
        .max()
    )

    first_rebalance_date = month_end_dates[
        month_end_dates <= config.PERIOD_START
    ].iloc[-1]

    list_rebalance_date = month_end_dates[
        month_end_dates >= first_rebalance_date
    ].tolist()

    df_ret = pd.DataFrame(
        0.0,
        index=df_data.index,
        columns=list_name,
    )

    index_tuples = [
        (name, date)
        for name in list_name
        for date in df_data.index
    ]

    multi_index = pd.MultiIndex.from_tuples(
        index_tuples,
        names=["Style", "Date"],
    )

    df_ret_by_product = pd.DataFrame(
        0.0,
        index=multi_index,
        columns=config.LIST_TICKERS,
    )
    df_weight_by_product = df_ret_by_product.copy()

    n = 0

    for index in df_data.loc[
        period_start_plus_one:config.PERIOD_END
    ].index:


        log_ret = df_data.loc[index, cols].values

        for style in list_style:

            weight = style.weight.loc[
                list_rebalance_date[n], config.LIST_TICKERS
            ].to_numpy()

            df_weight_by_product.loc[(style.name, index)] = weight
            product_ret = weight * log_ret

            df_ret.loc[index, style.name] = np.nansum(
                product_ret
            )

            df_ret_by_product.loc[
                (style.name, index)
            ] = product_ret

        if (
            n + 1 < len(list_rebalance_date)
            and index >= list_rebalance_date[n + 1]
        ):
            n += 1

    return df_ret, df_ret_by_product, df_weight_by_product
