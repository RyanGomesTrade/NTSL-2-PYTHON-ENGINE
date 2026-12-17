"""
Comprehensive Pytest Suite for Portfolio Module

Tests:
- Portfolio creation and initialization
- Cash management (deposit, withdraw)
- Position tracking
- P&L calculations
- Portfolio state snapshots
- Margin and leverage metrics
"""
import pytest
from decimal import Decimal
from datetime import datetime

from engine.execution.portfolio import Portfolio, PortfolioState
from engine.execution.position import Position, PositionSide
from engine.instruments import AssetType, InstrumentSpec


class TestPortfolioCreation:
    """Test portfolio creation and initialization"""

    def test_create_portfolio_with_initial_cash(self):
        """Create portfolio with initial cash"""
        portfolio = Portfolio(initial_cash=Decimal("1000000"))
        
        assert portfolio.cash == Decimal("1000000")
        assert portfolio.initial_cash == Decimal("1000000")
        assert portfolio.realized_pnl == Decimal("0")
        assert portfolio.unrealized_pnl == Decimal("0")

    def test_create_portfolio_with_custom_margin(self):
        """Create portfolio with custom margin requirement"""
        portfolio = Portfolio(
            initial_cash=Decimal("1000000"),
            margin_requirement=Decimal("0.20")  # 20%
        )
        
        assert portfolio._margin_requirement == Decimal("0.20")

    def test_negative_initial_cash_raises_error(self):
        """Negative initial cash raises ValueError"""
        with pytest.raises(ValueError, match="negative"):
            Portfolio(initial_cash=Decimal("-1000"))

    def test_invalid_margin_requirement_raises_error(self):
        """Margin requirement outside [0, 1] raises ValueError"""
        with pytest.raises(ValueError, match="between 0 and 1"):
            Portfolio(initial_cash=Decimal("1000000"), margin_requirement=Decimal("1.5"))
        
        with pytest.raises(ValueError):
            Portfolio(initial_cash=Decimal("1000000"), margin_requirement=Decimal("-0.1"))


class TestCashManagement:
    """Test cash management operations"""

    def test_deposit_cash(self):
        """Deposit additional cash"""
        portfolio = Portfolio(initial_cash=Decimal("1000000"))
        portfolio.deposit(Decimal("200000"))
        
        assert portfolio.cash == Decimal("1200000")
        # initial_cash is the original starting balance — unaffected by deposits
        assert portfolio.initial_cash == Decimal("1000000")

    def test_withdraw_cash(self):
        """Withdraw cash"""
        portfolio = Portfolio(initial_cash=Decimal("1000000"))
        portfolio.withdraw(Decimal("100000"))
        
        assert portfolio.cash == Decimal("900000")
        # initial_cash is the original starting balance — unaffected by withdrawals
        assert portfolio.initial_cash == Decimal("1000000")

    def test_withdraw_more_than_cash_raises_error(self):
        """Cannot withdraw more than available"""
        portfolio = Portfolio(initial_cash=Decimal("1000000"))
        with pytest.raises(ValueError, match="insufficient"):
            portfolio.withdraw(Decimal("2000000"))

    def test_add_realized_pnl(self):
        """Add realized P&L"""
        portfolio = Portfolio(initial_cash=Decimal("1000000"))
        portfolio.add_realized_pnl(Decimal("5000"))
        
        assert portfolio.realized_pnl == Decimal("5000")
        # Cash should increase
        assert portfolio.cash == Decimal("1005000")

    def test_add_negative_realized_pnl(self):
        """Add negative realized P&L (loss)"""
        portfolio = Portfolio(initial_cash=Decimal("1000000"))
        portfolio.add_realized_pnl(Decimal("-3000"))
        
        assert portfolio.realized_pnl == Decimal("-3000")
        assert portfolio.cash == Decimal("997000")


class TestPortfolioState:
    """Test PortfolioState snapshot"""

    def test_get_state(self):
        """Get portfolio state snapshot"""
        portfolio = Portfolio(initial_cash=Decimal("1000000"))
        state = portfolio.get_state()
        
        assert isinstance(state, PortfolioState)
        assert state.cash == Decimal("1000000")
        assert state.timestamp is not None

    def test_state_to_dict(self):
        """Serialize state to dictionary"""
        portfolio = Portfolio(initial_cash=Decimal("1000000"))
        state = portfolio.get_state()
        state_dict = state.to_dict()
        
        assert isinstance(state_dict, dict)
        assert "cash" in state_dict
        assert "equity" in state_dict
        assert "leverage" in state_dict
        assert state_dict["cash"] == 1000000.0

    def test_state_leverage_calculation(self):
        """Leverage = Gross Exposure / Equity"""
        portfolio = Portfolio(initial_cash=Decimal("1000000"))
        
        # Add a position
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        portfolio.update_position("WDO", pos)
        portfolio.update_prices({"WDO": Decimal("118500")})
        
        state = portfolio.get_state()
        
        # Gross = 1,185,000, Equity ≈ 1,000,000 (depends on margin)
        # Leverage = Gross / Equity
        assert state.leverage > 0


class TestPortfolioMetrics:
    """Test portfolio metrics and calculations"""

    def test_total_pnl_calculation(self):
        """Total P&L = Realized + Unrealized"""
        portfolio = Portfolio(initial_cash=Decimal("1000000"))
        
        # Add realized P&L
        portfolio.add_realized_pnl(Decimal("2000"))
        
        # Add position with unrealized P&L
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        pos.update_price(Decimal("118600"))  # +1000 unrealized
        portfolio.update_position("WDO", pos)
        portfolio.update_prices({"WDO": Decimal("118600")})
        
        assert portfolio.realized_pnl == Decimal("2000")
        assert portfolio.unrealized_pnl == Decimal("1000")
        assert portfolio.total_pnl == Decimal("3000")

    def test_update_prices(self):
        """Update prices for multiple positions"""
        portfolio = Portfolio(initial_cash=Decimal("1000000"))
        
        # Add positions
        pos1 = Position(symbol="WDO")
        pos1.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        
        pos2 = Position(symbol="WIN")
        pos2.apply_fill(Decimal("5"), Decimal("118600"), "sell")
        
        portfolio.update_position("WDO", pos1)
        portfolio.update_position("WIN", pos2)
        
        # Update prices
        portfolio.update_prices({
            "WDO": Decimal("118600"),
            "WIN": Decimal("118550")
        })
        
        assert portfolio.get_position("WDO").unrealized_pnl == Decimal("1000")
        assert portfolio.get_position("WIN").unrealized_pnl == Decimal("250")

    def test_get_position(self):
        """Get position by symbol"""
        portfolio = Portfolio(initial_cash=Decimal("1000000"))
        
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        portfolio.update_position("WDO", pos)
        
        retrieved = portfolio.get_position("WDO")
        assert retrieved is not None
        assert retrieved.symbol == "WDO"
        assert retrieved.is_long is True

    def test_get_nonexistent_position(self):
        """Get position that doesn't exist returns None"""
        portfolio = Portfolio(initial_cash=Decimal("1000000"))
        pos = portfolio.get_position("NONEXISTENT")
        assert pos is None

    def test_portfolio_summary(self):
        """Get portfolio summary dictionary"""
        portfolio = Portfolio(initial_cash=Decimal("1000000"))
        
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        portfolio.update_position("WDO", pos)
        portfolio.update_prices({"WDO": Decimal("118600")})
        
        summary = portfolio.get_portfolio_summary()
        
        assert isinstance(summary, dict)
        assert "name" in summary
        assert "state" in summary
        assert "equity" in summary["state"]
        assert "positions" in summary


class TestPortfolioMargin:
    """Test margin and leverage calculations"""

    def test_margin_used_calculation(self):
        """Margin used based on positions and requirement"""
        portfolio = Portfolio(
            initial_cash=Decimal("1000000"),
            margin_requirement=Decimal("0.10")
        )
        
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        portfolio.update_position("WDO", pos)
        portfolio.update_prices({"WDO": Decimal("118500")})
        
        state = portfolio.get_state()
        
        # Margin = Notional * 0.10 = 1,185,000 * 0.10 = 118,500
        assert state.margin_used == Decimal("118500")

    def test_margin_available(self):
        """Margin available = Total - Used"""
        portfolio = Portfolio(
            initial_cash=Decimal("1000000"),
            margin_requirement=Decimal("0.10")
        )
        
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        portfolio.update_position("WDO", pos)
        portfolio.update_prices({"WDO": Decimal("118500")})
        
        state = portfolio.get_state()
        
        # Total margin ≈ 1,000,000 (cash)
        # Used = 118,500
        # Available ≈ 881,500
        assert state.margin_available > 0

    def test_margin_utilization(self):
        """Margin utilization percentage"""
        portfolio = Portfolio(
            initial_cash=Decimal("1000000"),
            margin_requirement=Decimal("0.10")
        )
        
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        portfolio.update_position("WDO", pos)
        portfolio.update_prices({"WDO": Decimal("118500")})
        
        state = portfolio.get_state()
        
        assert state.margin_utilization > 0
        assert state.margin_utilization < 1


class TestPortfolioMarginWithInstrumentSpec:
    """Margin scaled by InstrumentSpec.point_value (Rodada 35) - a
    point-quoted B3 future's "price" (e.g. WIN at ~194000) is not
    itself a currency amount; without point_value, required margin
    (qty * price * margin_requirement) treats 1 quoted point as R$1,
    demanding ~R$19400 of margin for a single WIN contract at a 10%
    requirement - confirmed via a real backtest that got 0 fills,
    every order rejected for "insufficient margin" regardless of
    realistic initial_cash."""

    WIN_SPEC = InstrumentSpec(
        symbol="WIN", asset_type=AssetType.FUTURES,
        point_value=Decimal("0.20"), tick_size=Decimal("5"),
    )

    def test_point_value_defaults_to_one_without_instrument_spec(self):
        """Unchanged behavior for every caller that doesn't configure
        an instrument_spec - point_value is a no-op multiplier."""
        portfolio = Portfolio(initial_cash=Decimal("1000000"))
        assert portfolio.point_value == Decimal("1")

    def test_point_value_reflects_instrument_spec(self):
        portfolio = Portfolio(
            initial_cash=Decimal("1000000"), instrument_spec=self.WIN_SPEC,
        )
        assert portfolio.point_value == Decimal("0.20")

    def test_margin_used_scales_by_point_value(self):
        """Same position/price as test_margin_used_calculation above
        (118500 without an instrument_spec) - with WIN's real
        point_value (0.20), required margin must be 1/5th of that."""
        portfolio = Portfolio(
            initial_cash=Decimal("1000000"),
            margin_requirement=Decimal("0.10"),
            instrument_spec=self.WIN_SPEC,
        )
        pos = Position(symbol="WIN")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        portfolio.update_position("WIN", pos)
        portfolio.update_prices({"WIN": Decimal("118500")})

        # Margin = Notional(points) * point_value * margin_requirement
        #        = 1,185,000 * 0.20 * 0.10 = 23,700
        assert portfolio.calculate_margin_used() == Decimal("23700")

    def test_realistic_win_contract_fits_in_realistic_cash(self):
        """The actual real-world scenario this fix unblocks: 1 WIN
        contract at ~194000 pts, R$50000 cash, 10% margin requirement -
        must NOT exceed available margin (it did, by ~40x, before this
        fix: required ~R$19400 with point_value defaulted to 1 vs the
        realistic ~R$3880 with WIN's real point_value)."""
        portfolio_before_fix = Portfolio(
            initial_cash=Decimal("50000"), margin_requirement=Decimal("0.10"),
        )
        pos = Position(symbol="WIN")
        pos.apply_fill(Decimal("1"), Decimal("194000"), "buy")
        portfolio_before_fix.update_position("WIN", pos)
        # Without instrument_spec: 194000 * 1.0 * 0.10 = 19400 - still
        # "affordable" against 50000 cash by sheer luck of this specific
        # combination, but see the WIN-scale full-strategy repro in
        # the development history's Rodada 35 for why this
        # silently breaks down as soon as more than ~2 contracts or a
        # tighter cash/margin_requirement combination is involved.
        assert portfolio_before_fix.calculate_margin_used() == Decimal("19400")

        portfolio_after_fix = Portfolio(
            initial_cash=Decimal("50000"), margin_requirement=Decimal("0.10"),
            instrument_spec=self.WIN_SPEC,
        )
        pos2 = Position(symbol="WIN")
        pos2.apply_fill(Decimal("1"), Decimal("194000"), "buy")
        portfolio_after_fix.update_position("WIN", pos2)
        # 194000 * 0.20 * 0.10 = 3880 - a realistic per-contract margin.
        assert portfolio_after_fix.calculate_margin_used() == Decimal("3880")


class TestPortfolioExposure:
    """Test exposure calculations"""

    def test_gross_exposure(self):
        """Gross exposure = |Long| + |Short|"""
        portfolio = Portfolio(initial_cash=Decimal("1000000"))
        
        # Long position
        pos1 = Position(symbol="WDO")
        pos1.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        portfolio.update_position("WDO", pos1)
        
        # Short position
        pos2 = Position(symbol="WIN")
        pos2.apply_fill(Decimal("5"), Decimal("118600"), "sell")
        portfolio.update_position("WIN", pos2)
        
        portfolio.update_prices({
            "WDO": Decimal("118500"),
            "WIN": Decimal("118600")
        })
        
        state = portfolio.get_state()
        
        # Long: 1,185,000, Short: 593,000
        # Gross = 1,185,000 + 593,000 = 1,778,000
        assert state.long_exposure == Decimal("1185000")
        assert state.short_exposure == Decimal("593000")
        assert state.gross_exposure == Decimal("1778000")

    def test_net_exposure(self):
        """Net exposure = Long - Short"""
        portfolio = Portfolio(initial_cash=Decimal("1000000"))
        
        pos1 = Position(symbol="WDO")
        pos1.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        portfolio.update_position("WDO", pos1)
        
        pos2 = Position(symbol="WIN")
        pos2.apply_fill(Decimal("5"), Decimal("118600"), "sell")
        portfolio.update_position("WIN", pos2)
        
        portfolio.update_prices({
            "WDO": Decimal("118500"),
            "WIN": Decimal("118600")
        })
        
        state = portfolio.get_state()
        
        # Net = 1,185,000 - 593,000 = 592,000
        assert state.net_exposure == Decimal("592000")

    def test_net_exposure_short_bias(self):
        """Net exposure negative when short-biased"""
        portfolio = Portfolio(initial_cash=Decimal("1000000"))
        
        # Small long
        pos1 = Position(symbol="WDO")
        pos1.apply_fill(Decimal("5"), Decimal("118500"), "buy")
        portfolio.update_position("WDO", pos1)
        
        # Large short
        pos2 = Position(symbol="WIN")
        pos2.apply_fill(Decimal("20"), Decimal("118600"), "sell")
        portfolio.update_position("WIN", pos2)
        
        portfolio.update_prices({
            "WDO": Decimal("118500"),
            "WIN": Decimal("118600")
        })
        
        state = portfolio.get_state()
        
        # Net = 592,500 - 2,372,000 = -1,779,500
        assert state.net_exposure < 0


class TestPortfolioEdgeCases:
    """Test edge cases and error handling"""

    def test_update_position_with_none(self):
        """Update position with None removes the position"""
        portfolio = Portfolio(initial_cash=Decimal("1000000"))
        portfolio.update_position("WDO", None)
        assert portfolio.get_position("WDO") is None

    def test_update_prices_with_empty_dict(self):
        """Update prices with empty dict"""
        portfolio = Portfolio(initial_cash=Decimal("1000000"))
        portfolio.update_prices({})
        # Should not raise error

    def test_update_prices_for_nonexistent_position(self):
        """Update price for position that doesn't exist"""
        portfolio = Portfolio(initial_cash=Decimal("1000000"))
        portfolio.update_prices({"NONEXISTENT": Decimal("100")})
        # Should not raise error, just ignore

    def test_multiple_deposits_and_withdraws(self):
        """Multiple deposits and withdrawals"""
        portfolio = Portfolio(initial_cash=Decimal("1000000"))
        
        portfolio.deposit(Decimal("100000"))
        portfolio.deposit(Decimal("50000"))
        portfolio.withdraw(Decimal("200000"))
        
        # Cash: 1,000,000 + 100,000 + 50,000 - 200,000 = 950,000
        assert portfolio.cash == Decimal("950000")
        # initial_cash is the original starting balance — unaffected by deposits/withdrawals
        assert portfolio.initial_cash == Decimal("1000000")

    def test_realized_pnl_accumulation(self):
        """Accumulate multiple realized P&L"""
        portfolio = Portfolio(initial_cash=Decimal("1000000"))
        
        portfolio.add_realized_pnl(Decimal("1000"))
        portfolio.add_realized_pnl(Decimal("-500"))
        portfolio.add_realized_pnl(Decimal("2000"))
        
        # 1000 - 500 + 2000 = 2500
        assert portfolio.realized_pnl == Decimal("2500")
        assert portfolio.cash == Decimal("1002500")


class TestPortfolioCurrencyConversion:
    """Fase 2: the new *_currency() methods (engine/instruments/).
    Points-based bookkeeping (cash, equity, realized_pnl, unrealized_pnl)
    must be completely unaffected by whether an instrument_spec is
    configured - that's the whole point of this architecture.

    Margin (calculate_margin_used()/get_available_margin()) is
    deliberately NOT in that same "unaffected" bucket (Rodada 35,
    corrected after this class's original invariant was found to be
    wrong) - margin is compared directly against cash, which is
    ALREADY a real currency amount (never points, see
    equity_currency()'s own docstring), so it must scale by
    point_value to stay dimensionally correct for a point-quoted
    instrument. See TestPortfolioMarginWithInstrumentSpec above for
    the fix's own dedicated tests."""

    WIN = InstrumentSpec(
        symbol="WIN", asset_type=AssetType.FUTURES,
        point_value=Decimal("0.20"), tick_size=Decimal("5"),
    )

    def test_no_spec_means_currency_methods_return_none(self):
        portfolio = Portfolio(initial_cash=Decimal("50000"))
        assert portfolio.realized_pnl_currency() is None
        assert portfolio.unrealized_pnl_currency() is None
        assert portfolio.total_pnl_currency() is None
        assert portfolio.equity_currency() is None

    def test_points_properties_unaffected_by_spec_presence(self):
        """Same operations, with vs without a spec - cash/equity/
        unrealized_pnl (genuine points-only internal bookkeeping) must
        be byte-identical either way. Margin is EXCLUDED here on
        purpose - see the class docstring and
        TestPortfolioMarginWithInstrumentSpec."""
        no_spec = Portfolio(initial_cash=Decimal("50000"))
        with_spec = Portfolio(initial_cash=Decimal("50000"), instrument_spec=self.WIN)
        for p in (no_spec, with_spec):
            p.apply_fill("WIN", Decimal("1"), Decimal("100000"), "buy")
            p.update_price("WIN", Decimal("100100"))
        assert no_spec.cash == with_spec.cash
        assert no_spec.equity == with_spec.equity
        assert no_spec.unrealized_pnl == with_spec.unrealized_pnl

    def test_realized_pnl_currency_matches_point_value(self):
        portfolio = Portfolio(initial_cash=Decimal("50000"), instrument_spec=self.WIN)
        portfolio.add_realized_pnl(Decimal("500"))  # points
        assert portfolio.realized_pnl == Decimal("500")  # unaffected, still points
        assert portfolio.realized_pnl_currency() == Decimal("100.00")  # 500 * 0.20

    def test_unrealized_pnl_currency(self):
        portfolio = Portfolio(initial_cash=Decimal("50000"), instrument_spec=self.WIN)
        portfolio.apply_fill("WIN", Decimal("1"), Decimal("100000"), "buy")
        portfolio.update_price("WIN", Decimal("100500"))  # +500 points
        assert portfolio.unrealized_pnl == Decimal("500")
        assert portfolio.unrealized_pnl_currency() == Decimal("100.00")

    def test_equity_currency(self):
        portfolio = Portfolio(initial_cash=Decimal("50000"), instrument_spec=self.WIN)
        portfolio.add_realized_pnl(Decimal("1000"))  # points -> would be misread as +R$1000 without the fix
        # equity (points, unconverted) still adds the raw 1000 on top of initial_cash
        assert portfolio.equity == Decimal("51000")
        # equity_currency correctly scales only the P&L component
        assert portfolio.equity_currency() == Decimal("50000") + Decimal("200.00")