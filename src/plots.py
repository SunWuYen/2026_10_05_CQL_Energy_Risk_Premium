from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config


def _finish(
    fig,
    save_path: Path | None,
    show: bool,
    plot_data: pd.DataFrame,
) -> None:
    """Save the figure and plotted data when requested, then optionally show it."""
    plt.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plot_data.to_csv(save_path.with_suffix(".csv"), index_label="Date")
    if show:
        plt.show()


def plot_cumulative_returns(
    df_ret,
    benchmark="EWI",
    title="Cumulative Log Returns Over Time",
    figsize=(12, 6),
    save_path: Path | None = None,
    show: bool = True,
):
    """Plot cumulative log returns, highlighting benchmark if present.

    df_ret is a date-indexed table of daily strategy log returns. The plot
    starts at the second observation on or after PERIOD_START and ends at
    PERIOD_END; values are cumulative sums, not compounded simple returns.
    If save_path is provided, save the figure at 300 DPI and the plotted
    series to a same-named CSV. Show the figure only if show is True.

    Return (figure, axes); the caller is responsible for closing the figure.
    """
    period_start_plus_one = df_ret.index[df_ret.index >= config.PERIOD_START][1]
    
    # Cumulative log returns
    df_plot = df_ret.loc[
        period_start_plus_one:config.PERIOD_END
    ].cumsum()

    # All columns except benchmark
    regular_columns = [
        col for col in df_plot.columns
        if col != benchmark
    ]

    # Plot
    fig, ax = plt.subplots(figsize=figsize)

    df_plot[regular_columns].plot(
        ax=ax,
        linewidth=1.5,
        alpha=0.7,
        color=plt.get_cmap("tab20").colors[:len(regular_columns)],
    )

    # Highlight benchmark
    if benchmark in df_plot.columns:
        df_plot[benchmark].plot(
            ax=ax,
            linewidth=1.5,
            alpha=0.7,
            color="black",
            label=benchmark,
        )

    # Aesthetics
    ax.set_title(
        title,
        fontsize=16,
        weight="bold",
    )
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Cumulative Log Return", fontsize=12)

    ax.grid(
        True,
        linestyle="--",
        alpha=0.3,
    )

    ax.legend(
        title="Style Portfolio",
        fontsize=10,
        title_fontsize=11,
        loc="upper left",
    )

    ax.spines[["top", "right"]].set_visible(False)

    _finish(fig, save_path, show, df_plot)

    return fig, ax


def plot_style_decomposition(
    df_ret_by_product,
    title="Cumulative Product-level Contributions for EWI",
    figsize=(12, 6),
    save_path: Path | None = None,
    show: bool = True,
):
    """Plot cumulative product-level log-return contributions for EWI.

    df_ret_by_product has a (style, date) MultiIndex and one column per
    product. Select EWI, slice PERIOD_START through PERIOD_END, and cumulatively
    sum each product's contributions. Missing cumulative values are forward
    filled.

    If save_path is provided, save the figure at 300 DPI and the plotted
    series to a same-named CSV. Show the figure only if show is True.
    Return (figure, axes); the caller is responsible for closing the figure.
    """
     
    df_plot = (
        df_ret_by_product
        .loc['EWI']
        .loc[config.PERIOD_START:config.PERIOD_END]
        .cumsum()
        .ffill()
    )

    fig, ax = plt.subplots(figsize=figsize)

    df_plot.plot(
        ax=ax,
        linewidth=1.5,
        alpha=0.7,
    )

    ax.set_title(
        title,
        fontsize=16,
        weight="bold",
    )

    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Cumulative Log Return", fontsize=12)

    ax.grid(
        True,
        linestyle="--",
        alpha=0.3,
    )

    ax.legend(
        title="Products",
        fontsize=10,
        title_fontsize=11,
        loc="upper left",
    )

    ax.spines[["top", "right"]].set_visible(False)

    _finish(fig, save_path, show, df_plot)

    return fig, ax


def plot_grouped_contribution(
    df_ret_by_product,
    group_map,
    title="Cumulative Grouped Contributions for EWI",
    figsize=(12, 6),
    save_path: Path | None = None,
    show: bool = True,
):
    """Plot cumulative EWI contributions grouped by product.

    df_ret_by_product has a (style, date) MultiIndex and product columns;
    group_map maps group names to product names. Each area is the cumulative
    sum of its products' daily contributions, and the black line is their
    combined total. The plotted dates run from PERIOD_START through PERIOD_END.
    Each product must appear in exactly one group; missing, duplicate, or
    unknown products raise ValueError. "Total" is reserved for the total line.

    If save_path is provided, save the figure at 300 DPI and the plotted
    series to a same-named CSV. Show the figure only if show is True.
    Return (figure, axes); the caller is responsible for closing the figure.
    """

    # Daily product-level contributions
    df_daily_ret = (
        df_ret_by_product
        .loc['EWI']
        .loc[config.PERIOD_START:config.PERIOD_END]
    )

    if not df_daily_ret.columns.is_unique:
        raise ValueError("Product columns must be unique.")

    product_counts = Counter(
        product for products in group_map.values() for product in products
    )
    product_columns = set(df_daily_ret.columns)
    missing = product_columns - product_counts.keys()
    unknown = product_counts.keys() - product_columns
    duplicates = [product for product, count in product_counts.items() if count > 1]
    errors = []
    if missing:
        errors.append(f"missing products: {sorted(missing, key=str)}")
    if duplicates:
        errors.append(f"duplicate products: {sorted(duplicates, key=str)}")
    if unknown:
        errors.append(f"unknown products: {sorted(unknown, key=str)}")
    if "Total" in group_map:
        errors.append("'Total' is a reserved group name")
    if errors:
        raise ValueError("Invalid group_map: " + "; ".join(errors))

    # Group-level daily contributions
    df_group_contrib = pd.DataFrame(
        index=df_daily_ret.index
    )

    for group_name, products in group_map.items():
        df_group_contrib[group_name] = (
            df_daily_ret[products]
            .sum(axis=1)
        )

    # Total portfolio contribution
    df_group_contrib["Total"] = (
        df_group_contrib.sum(axis=1)
    )

    # Cumulative contribution
    df_cum_ret = (
        df_group_contrib
        .cumsum()
        .ffill()
    )

    # Plot
    fig, ax = plt.subplots(
        figsize=figsize,
    )

    base = np.zeros(len(df_cum_ret))

    for group_name in group_map:
        top = base + df_cum_ret[group_name].values

        ax.fill_between(
            df_cum_ret.index,
            base,
            top,
            label=group_name,
            alpha=0.6,
        )

        base = top

    # Total portfolio
    df_cum_ret["Total"].plot(
        ax=ax,
        color="black",
        linewidth=2,
        label="EWI",
    )

    ax.set_title(
        title,
        fontsize=16,
        weight="bold",
    )

    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Cumulative Log Return", fontsize=12)

    ax.grid(
        True,
        linestyle="--",
        alpha=0.3,
    )

    ax.legend(
        title="Groups",
        fontsize=10,
        title_fontsize=11,
        loc="upper left",
    )

    ax.spines[["top", "right"]].set_visible(False)

    _finish(fig, save_path, show, df_cum_ret)

    return fig, ax
