"""Turnover and transaction-cost bound for the cross-sectional portfolios.

Reads the backtest outputs (outputs/<style>/weight_by_product.csv and
ret_by_product.csv) and measures how much each style portfolio trades at the
monthly rebalance, then bounds the damage that proportional transaction costs
do to its returns. Follows Fernandez-Perez, Fuertes and Miffre (2021), Section 5.1:

  * turnover per rebalance  TO_t = sum_i | w_{i,t+} - w_{i,t}^drift |
    where w^drift = w_{i,t-1} * exp(r_i) is the weight of the position after
    drift between rebalances (FFM Eq. 4).

  * net return  r_net = r_gross - TC * sum_i |trade_i|  (FFM Eq. 5), charged
    on the rebalance day, with TC in basis points of traded notional.

Limitations: roll trades are not included, and market impact and position-size
effects are ignored. The configured TC is applied consistently to every
contract and to each unit of absolute trade.

Usage: python src/turnover.py                 # csffm and csvol
       python src/turnover.py --style csffm
       python src/turnover.py --tc 6.7 20 50  # TC grid in bp
"""
import argparse

import numpy as np
import pandas as pd

import config

REBALANCES_PER_YEAR = 12


def load_outputs(style_dir):
    w = pd.read_csv(style_dir / "weight_by_product.csv",
                    index_col=[0, 1], parse_dates=[1])
    r = pd.read_csv(style_dir / "ret_by_product.csv",
                    index_col=[0, 1], parse_dates=[1])
    return w, r


def rebalance_trades(w, r):
    """Trades at each rebalance of one style.

    w, r: daily weights and daily weighted log returns by product (one style,
    indexed by date). Monthly targets apply on the first observation of the
    next month, even if the target is unchanged. Initial portfolio formation
    is excluded, but a portfolio already invested at the start is retained.

    Returns (trades, drifted_trades): per-product signed trades at each
    rebalance date, relative to the drifted old weights and to the old
    weights respectively (the second ignores within-month drift).
    """
    w = w.loc[config.PERIOD_START:config.PERIOD_END]
    r = r.loc[config.PERIOD_START:config.PERIOD_END]

    month = w.index.to_period("M")
    month_starts = np.flatnonzero(month[1:] != month[:-1]) + 1
    has_position = w.abs().gt(0).any(axis=1).cummax()

    dates, trades, trades_nodrift = [], [], []
    previous_start = 0
    for position in month_starts:
        date = w.index[position]
        if not has_position.iloc[position - 1]:
            previous_start = position
            continue
        w_old = w.iloc[position - 1]
        # ret_by_product stores w * contract log return. Divide by the constant
        # holding weight before summing so each contract drifts independently.
        r_seg = r.loc[w.index[previous_start:position]].div(
            w_old.replace(0, np.nan),
            axis=1,
        ).sum().fillna(0.0)
        w_drift = w_old * np.exp(r_seg)
        w_new = w.iloc[position]
        dates.append(date)
        trades.append(w_new - w_drift)
        trades_nodrift.append(w_new - w_old)
        previous_start = position
    index = pd.DatetimeIndex(dates, name=w.index.name)
    return (
        pd.DataFrame(trades, index=index, columns=w.columns),
        pd.DataFrame(trades_nodrift, index=index, columns=w.columns),
    )


def period_slice(obj, start, end):
    return obj.loc[start:end]


def turnover_table(style_dir, tc_grid=config.DEFAULT_TC_BP):
    w_all, r_all = load_outputs(style_dir)
    ret = pd.read_csv(style_dir / "ret.csv", index_col=0, parse_dates=True)
    ret = ret.loc[config.PERIOD_START:]

    rows, per_product = [], {}
    for style in w_all.index.get_level_values(0).unique():
        trades, trades_nd = rebalance_trades(w_all.loc[style], r_all.loc[style])
        to = trades.abs().sum(axis=1)
        to_nd = trades_nd.abs().sum(axis=1)
        per_product[style] = trades.abs().mean()

        for label, (start, end) in config.PERFORMANCE_SUBPERIODS.items():
            to_p = period_slice(to, start, end)
            ret_p = period_slice(ret[style], start, end)
            gross_mean = ret_p.mean() * config.ANNUALIZATION
            gross_sd = ret_p.std() * np.sqrt(config.ANNUALIZATION)
            ann_to = to_p.mean() * REBALANCES_PER_YEAR
            row = {
                "Style": style,
                "Period": label,
                "Rebalances": len(to_p),
                "Avg turnover per month": to_p.mean(),
                "Avg turnover per month (no drift)":
                    period_slice(to_nd, start, end).mean(),
                "Annualized turnover": ann_to,
                "Gross mean (ann.)": gross_mean,
                "Gross Sharpe": gross_mean / gross_sd if gross_sd else np.nan,
            }
            for tc in tc_grid:
                cost = pd.Series(0.0, index=ret_p.index)
                trade_dates = to_p.index.intersection(ret_p.index)
                cost.loc[trade_dates] = to_p.loc[trade_dates] * tc * 1e-4
                net = ret_p - cost
                net_mean = net.mean() * config.ANNUALIZATION
                net_sd = net.std() * np.sqrt(config.ANNUALIZATION)
                row[f"Net mean @ {tc:g}bp"] = net_mean
                row[f"Net Sharpe @ {tc:g}bp"] = (
                    net_mean / net_sd if net_sd else np.nan)
                row[f"Annual cost drag @ {tc:g}bp"] = gross_mean - net_mean
            rows.append(row)
    summary = pd.DataFrame(rows)
    product = pd.DataFrame(per_product).T
    product.index.name = "Style"
    product.columns.name = "Avg |trade| per month"
    return summary, product


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--style", choices=["csffm", "csvol", "all"],
                        default="all")
    parser.add_argument("--tc", type=float, nargs="+",
                        default=list(config.DEFAULT_TC_BP),
                        help="proportional transaction costs in basis points")
    args = parser.parse_args()

    styles = ["csffm", "csvol"] if args.style == "all" else [args.style]
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    for name in styles:
        style_dir = config.OUTPUTS_DIR / name
        summary, product = turnover_table(style_dir, tuple(args.tc))
        summary.to_csv(style_dir / "turnover_summary.csv", index=False)
        product.to_csv(style_dir / "turnover_by_product.csv")
        print(f"\n=== {name}: EWI ===")
        print(summary[summary["Style"] == "EWI"].set_index("Period").T
              .to_string(float_format=lambda x: f"{x:,.4f}"))
        print(f"\n=== {name}: avg |trade| per month by product, EWI ===")
        print(product.loc["EWI"].round(4).to_string())
        print(f"wrote {style_dir / 'turnover_summary.csv'}")


if __name__ == "__main__":
    main()
