"""Tests for StatisticsEngine.compute() - the pure, engine-agnostic
statistics pipeline (engine/statistics/models.py + engine.py).
"""
from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal

from engine.instruments import Side
from engine.statistics.engine import StatisticsEngine
from engine.statistics.models import EquityCurve, EquityPoint, StatisticsInput, TradeResult

T0 = datetime(2026, 1, 1, 9, 0)


def _trade(side, entry_price, exit_price, pnl_currency, minutes_offset, commission=Decimal("0")):
    entry_time = T0 + timedelta(minutes=minutes_offset)
    exit_time = entry_time + timedelta(minutes=1)
    return TradeResult(
        symbol="WIN", side=side, quantity=Decimal("1"),
        entry_price=Decimal(str(entry_price)), entry_time=entry_time,
        exit_price=Decimal(str(exit_price)), exit_time=exit_time,
        pnl_points=Decimal("0"),  # not used by compute() - only pnl_currency is
        pnl_currency=Decimal(str(pnl_currency)),
        commission_currency=commission,
    )


def _flat_equity_curve(initial_cash=Decimal("50000"), n=5):
    points = tuple(
        EquityPoint(
            timestamp=T0 + timedelta(minutes=i), equity_currency=initial_cash,
            realized_pnl_currency=Decimal("0"), unrealized_pnl_currency=Decimal("0"),
            has_open_position=False,
        )
        for i in range(n)
    )
    return EquityCurve(points=points, initial_cash=initial_cash, currency="BRL", symbol="WIN")


FOUR_TRADES = [
    _trade(Side.LONG, "100000", "100500", "100.00", 0),
    _trade(Side.LONG, "100500", "100300", "-40.00", 2),
    _trade(Side.SHORT, "100300", "100600", "-60.00", 4),
    _trade(Side.LONG, "100600", "101100", "100.00", 6),
]


class TestTradeCounts:
    def test_win_rate_and_counts(self):
        result = StatisticsEngine.compute(StatisticsInput(
            trades=tuple(FOUR_TRADES), equity_curve=_flat_equity_curve(),
            initial_cash=Decimal("50000"),
        ))
        assert result.total_trades == 4
        assert result.winning_trades == 2
        assert result.losing_trades == 2
        assert result.breakeven_trades == 0
        assert result.win_rate_pct == Decimal("50")

    def test_avg_win_loss_and_pnl(self):
        result = StatisticsEngine.compute(StatisticsInput(
            trades=tuple(FOUR_TRADES), equity_curve=_flat_equity_curve(),
            initial_cash=Decimal("50000"),
        ))
        assert result.avg_win_currency == Decimal("100.00")
        assert result.avg_loss_currency == Decimal("-50.00")
        assert result.total_net_pnl_currency == Decimal("100.00")
        assert result.avg_trade_currency == Decimal("25.00")
        assert result.expectancy_currency == result.avg_trade_currency
        assert result.largest_win_currency == Decimal("100.00")
        assert result.largest_loss_currency == Decimal("-60.00")

    def test_profit_factor(self):
        result = StatisticsEngine.compute(StatisticsInput(
            trades=tuple(FOUR_TRADES), equity_curve=_flat_equity_curve(),
            initial_cash=Decimal("50000"),
        ))
        # gross win 200, gross loss 100 -> 2.0
        assert result.profit_factor == Decimal("2")

    def test_consecutive_streaks(self):
        # order: W, L, L, W
        result = StatisticsEngine.compute(StatisticsInput(
            trades=tuple(FOUR_TRADES), equity_curve=_flat_equity_curve(),
            initial_cash=Decimal("50000"),
        ))
        assert result.consecutive_wins == 1
        assert result.consecutive_losses == 2

    def test_commission_reduces_net_pnl_and_avg_win(self):
        trades = [
            _trade(Side.LONG, "100000", "100500", "100.00", 0, commission=Decimal("5")),
        ]
        result = StatisticsEngine.compute(StatisticsInput(
            trades=tuple(trades), equity_curve=_flat_equity_curve(), initial_cash=Decimal("50000"),
        ))
        assert result.total_commission_currency == Decimal("5")
        assert result.total_net_pnl_currency == Decimal("95.00")
        # avg_win/largest_win are NET, like every other trade-level
        # figure (Rodada 43). Gross stays recoverable as
        # total_net_pnl + total_commission.
        assert result.avg_win_currency == Decimal("95.00")
        assert result.largest_win_currency == Decimal("95.00")


class TestCommissionIsAppliedBeforeClassifying:
    """Regression for Rodada 43. A run of 185 real WINQ26 trades came
    back reporting win rate 50.3% and profit factor 1.14 ("Lucrativo")
    next to a -12.78% return, because winners/losers/profit_factor were
    classified on gross P&L while total_net_pnl, avg_trade and the
    equity curve were already net. Costs were ~R$35/trade against
    ~R$1/trade of gross edge, so nearly every "winner" was a real
    loser."""

    # +2 gross, -35 commission -> -33 net. Gross says winner.
    THIN_EDGE = [
        _trade(Side.LONG, "100000", "100010", "2.00", i * 2, commission=Decimal("35"))
        for i in range(4)
    ]

    def test_trade_that_loses_after_costs_is_not_a_winner(self):
        result = StatisticsEngine.compute(StatisticsInput(
            trades=tuple(self.THIN_EDGE), equity_curve=_flat_equity_curve(),
            initial_cash=Decimal("50000"),
        ))
        assert result.winning_trades == 0
        assert result.losing_trades == 4
        assert result.win_rate_pct == Decimal("0")

    def test_profit_factor_below_one_when_net_pnl_is_negative(self):
        result = StatisticsEngine.compute(StatisticsInput(
            trades=tuple(self.THIN_EDGE), equity_curve=_flat_equity_curve(),
            initial_cash=Decimal("50000"),
        ))
        assert result.total_net_pnl_currency == Decimal("-132.00")
        # No winners at all -> no gross profit to divide. The old gross
        # classification reported 1.14 here, labelling a losing run
        # profitable.
        assert result.profit_factor == Decimal("0")
        assert result.profit_factor < 1

    def test_consecutive_streaks_use_net(self):
        result = StatisticsEngine.compute(StatisticsInput(
            trades=tuple(self.THIN_EDGE), equity_curve=_flat_equity_curve(),
            initial_cash=Decimal("50000"),
        ))
        assert result.consecutive_wins == 0
        assert result.consecutive_losses == 4

    def test_mixed_run_profit_factor_is_net(self):
        trades = [
            # +100 gross / -10 cost -> +90 net
            _trade(Side.LONG, "100000", "100500", "100.00", 0, commission=Decimal("10")),
            # -40 gross / -10 cost -> -50 net
            _trade(Side.LONG, "100500", "100300", "-40.00", 2, commission=Decimal("10")),
        ]
        result = StatisticsEngine.compute(StatisticsInput(
            trades=tuple(trades), equity_curve=_flat_equity_curve(),
            initial_cash=Decimal("50000"),
        ))
        assert result.total_net_pnl_currency == Decimal("40.00")
        # net 90 / net 50 = 1.8 (gross would have been 100/40 = 2.5)
        assert result.profit_factor == Decimal("1.8")
        assert result.avg_win_currency == Decimal("90.00")
        assert result.avg_loss_currency == Decimal("-50.00")


class TestBestWorstTradePct:
    def test_uses_raw_prices_not_currency(self):
        """Best/worst trade % is a pure price ratio - it legitimately
        reads entry_price/exit_price (see the responsibility table:
        this is the one metric explicitly allowed to consume prices
        directly), but must never derive it from pnl_currency."""
        result = StatisticsEngine.compute(StatisticsInput(
            trades=tuple(FOUR_TRADES), equity_curve=_flat_equity_curve(),
            initial_cash=Decimal("50000"),
        ))
        expected_best = (Decimal("100500") / Decimal("100000") - 1) * 100
        expected_worst = (Decimal("100300") / Decimal("100600") - 1) * 100  # SHORT trade 3
        assert result.best_trade_pct == expected_best
        assert result.worst_trade_pct == expected_worst


class TestNeverRecomputesPnlFromPrices:
    def test_pnl_stats_ignore_price_inconsistency(self):
        """Prices say this trade lost money (entry > exit on a LONG),
        but pnl_currency explicitly says it won. StatisticsEngine must
        trust pnl_currency exclusively for every PnL-based metric - it
        never re-derives PnL from entry_price/exit_price."""
        contradictory_trade = TradeResult(
            symbol="WIN", side=Side.LONG, quantity=Decimal("1"),
            entry_price=Decimal("100500"), entry_time=T0,
            exit_price=Decimal("100000"), exit_time=T0 + timedelta(minutes=1),
            pnl_points=Decimal("999999"),  # also intentionally inconsistent
            pnl_currency=Decimal("100.00"),  # declared: a WIN
        )
        result = StatisticsEngine.compute(StatisticsInput(
            trades=(contradictory_trade,), equity_curve=_flat_equity_curve(),
            initial_cash=Decimal("50000"),
        ))
        assert result.winning_trades == 1
        assert result.losing_trades == 0
        assert result.total_net_pnl_currency == Decimal("100.00")


class TestDrawdown:
    def test_max_and_avg_drawdown(self):
        points = (
            EquityPoint(T0, Decimal("50000"), Decimal("0"), Decimal("0"), False),
            EquityPoint(T0 + timedelta(minutes=1), Decimal("50200"), Decimal("0"), Decimal("0"), False),
            EquityPoint(T0 + timedelta(minutes=2), Decimal("49800"), Decimal("0"), Decimal("0"), False),
            EquityPoint(T0 + timedelta(minutes=3), Decimal("50100"), Decimal("0"), Decimal("0"), False),
            EquityPoint(T0 + timedelta(minutes=4), Decimal("50250"), Decimal("0"), Decimal("0"), False),
        )
        curve = EquityCurve(points=points, initial_cash=Decimal("50000"), currency="BRL", symbol="WIN")
        result = StatisticsEngine.compute(StatisticsInput(
            trades=(), equity_curve=curve, initial_cash=Decimal("50000"),
        ))
        expected_pct = (Decimal("50200") - Decimal("49800")) / Decimal("50200") * 100
        assert result.max_drawdown_pct == expected_pct
        assert result.max_drawdown_currency == Decimal("400")
        assert result.max_drawdown_duration == timedelta(minutes=3)

    def test_no_drawdown_on_monotonic_curve(self):
        curve = _flat_equity_curve()
        result = StatisticsEngine.compute(StatisticsInput(
            trades=(), equity_curve=curve, initial_cash=Decimal("50000"),
        ))
        assert result.max_drawdown_pct == Decimal("0")
        assert result.max_drawdown_currency == Decimal("0")
        assert result.max_drawdown_duration is None


class TestSqnAndKelly:
    def test_sqn_and_kelly_are_computed(self):
        result = StatisticsEngine.compute(StatisticsInput(
            trades=tuple(FOUR_TRADES), equity_curve=_flat_equity_curve(),
            initial_cash=Decimal("50000"),
        ))
        # sanity: SQN should be finite and reflect a modestly profitable,
        # not wildly stable, system (small sample) - not asserting exact
        # value since it's a statistical descriptor, just non-degenerate.
        assert result.sqn != Decimal("0")
        assert Decimal("-0.5") <= result.kelly_criterion <= Decimal("1")

    def test_sqn_zero_with_fewer_than_two_trades(self):
        result = StatisticsEngine.compute(StatisticsInput(
            trades=(FOUR_TRADES[0],), equity_curve=_flat_equity_curve(),
            initial_cash=Decimal("50000"),
        ))
        assert result.sqn == Decimal("0")


class TestEquityAndReturn:
    def test_final_equity_and_return(self):
        points = (
            EquityPoint(T0, Decimal("50000"), Decimal("0"), Decimal("0"), False),
            EquityPoint(T0 + timedelta(minutes=1), Decimal("51000"), Decimal("1000"), Decimal("0"), False),
        )
        curve = EquityCurve(points=points, initial_cash=Decimal("50000"), currency="BRL", symbol="WIN")
        result = StatisticsEngine.compute(StatisticsInput(
            trades=(), equity_curve=curve, initial_cash=Decimal("50000"),
        ))
        assert result.final_equity_currency == Decimal("51000")
        assert result.total_return_pct == Decimal("2")

    def test_empty_equity_curve_falls_back_to_initial_cash(self):
        curve = EquityCurve(points=(), initial_cash=Decimal("50000"), currency="BRL", symbol="WIN")
        result = StatisticsEngine.compute(StatisticsInput(
            trades=(), equity_curve=curve, initial_cash=Decimal("50000"),
        ))
        assert result.final_equity_currency == Decimal("50000")
        assert result.total_return_pct == Decimal("0")


class TestExposureTime:
    def test_exposure_time_pct(self):
        points = tuple(
            EquityPoint(T0 + timedelta(minutes=i), Decimal("50000"), Decimal("0"), Decimal("0"), has_open)
            for i, has_open in enumerate([False, True, True, False])
        )
        curve = EquityCurve(points=points, initial_cash=Decimal("50000"), currency="BRL", symbol="WIN")
        result = StatisticsEngine.compute(StatisticsInput(
            trades=(), equity_curve=curve, initial_cash=Decimal("50000"),
        ))
        assert result.exposure_time_pct == Decimal("50")


class TestRiskRatiosAreNoneWhenNotMeasurable:
    """Rodada 44: every annualized figure is built from CALENDAR-DAILY
    equity samples, so a backtest spanning two calendar days yields a
    single daily return, _stdev needs two, and volatility comes back 0.
    Sharpe/Sortino used to be reported as 0 in that case - identical on
    screen to a real measurement of zero risk-adjusted return, which is
    exactly how a two-day intraday run came to display "Sharpe 0.00".
    """

    @staticmethod
    def _curve(days: int, step: Decimal = Decimal("500")):
        equity = Decimal("50000")
        points = []
        for d in range(days):
            equity += step if d % 2 == 0 else -step / 2
            points.append(EquityPoint(
                timestamp=datetime(2026, 1, 1, 17, 0) + timedelta(days=d),
                equity_currency=equity,
                realized_pnl_currency=equity - Decimal("50000"),
                unrealized_pnl_currency=Decimal("0"),
                has_open_position=False,
            ))
        return EquityCurve(points=tuple(points), initial_cash=Decimal("50000"),
                           currency="BRL", symbol="WIN")

    def test_two_calendar_days_yields_none_not_zero(self):
        result = StatisticsEngine.compute(StatisticsInput(
            trades=tuple(FOUR_TRADES), equity_curve=self._curve(2),
            initial_cash=Decimal("50000"),
        ))
        assert result.sharpe_ratio is None
        assert result.sortino_ratio is None

    def test_enough_days_yields_a_real_number(self):
        result = StatisticsEngine.compute(StatisticsInput(
            trades=tuple(FOUR_TRADES), equity_curve=self._curve(10),
            initial_cash=Decimal("50000"),
        ))
        assert result.sharpe_ratio is not None
        assert result.sharpe_ratio != Decimal("0")


class TestNoSideEffects:
    def test_compute_does_not_mutate_inputs(self):
        trades_tuple = tuple(FOUR_TRADES)
        curve = _flat_equity_curve()
        input_obj = StatisticsInput(trades=trades_tuple, equity_curve=curve, initial_cash=Decimal("50000"))
        StatisticsEngine.compute(input_obj)
        assert input_obj.trades == trades_tuple
        assert input_obj.equity_curve is curve
        assert input_obj.equity_curve.points == curve.points
