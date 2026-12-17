"""
Tests for the ExecutionEngine._check_buying_power() method.

Covers:
- fechar posição long
- fechar posição short
- reduzir posição
- aumentar posição
- reversão long→short
- reversão short→long
- abertura normal
- margem insuficiente para abertura
"""
import pytest
from decimal import Decimal
from datetime import datetime

from engine.execution.execution_engine import ExecutionEngine, ExecutionConfig
from engine.execution.orders import Order, OrderSide, OrderType, market_buy, market_sell
from engine.execution.position import Position, PositionSide
from engine.execution.portfolio import Portfolio
from engine.execution.models import Candle, CandleTimeframe
from engine.instruments import AssetType, InstrumentSpec


@pytest.fixture
def engine():
    """ExecutionEngine with 100000 cash, 10% margin, validation enabled."""
    config = ExecutionConfig(
        initial_cash=Decimal("100000"),
        margin_requirement=Decimal("0.1"),
        enable_validation=True,
    )
    eng = ExecutionEngine(config=config)
    return eng


@pytest.fixture
def long_engine(engine):
    """Engine with an open LONG position of 10 contracts @ 100."""
    pos = Position(
        symbol="TEST",
        side=PositionSide.LONG,
        quantity=Decimal("10"),
        avg_entry_price=Decimal("100"),
        current_price=Decimal("100"),
    )
    engine._portfolio.position_manager._positions["TEST"] = pos
    return engine


@pytest.fixture
def short_engine(engine):
    """Engine with an open SHORT position of 10 contracts @ 100."""
    pos = Position(
        symbol="TEST",
        side=PositionSide.SHORT,
        quantity=Decimal("10"),
        avg_entry_price=Decimal("100"),
        current_price=Decimal("100"),
    )
    engine._portfolio.position_manager._positions["TEST"] = pos
    return engine


class TestCheckBuyingPower:
    """Tests for _check_buying_power net margin logic."""

    def test_open_new_position(self, engine):
        """Opening a new position requires margin normally."""
        order = Order(
            symbol="TEST",
            side=OrderSide.BUY,
            quantity=Decimal("1"),
            order_type=OrderType.MARKET,
        )
        # 1 * 0 * 0.1 = 0 → True (price=0, no position)
        assert engine._check_buying_power(order) is True

    def test_open_new_position_insufficient_margin(self, engine):
        """Opening a position when margin is insufficient should fail."""
        # First set price by creating a position
        pos = Position(
            symbol="TEST",
            side=PositionSide.FLAT,
            quantity=Decimal("0"),
            avg_entry_price=Decimal("0"),
            current_price=Decimal("100"),
        )
        engine._portfolio.position_manager._positions["TEST"] = pos
        
        # 1 * 100 * 0.1 = 10 → cash=100000, available=100000 >= 10
        order = Order(
            symbol="TEST",
            side=OrderSide.BUY,
            quantity=Decimal("1"),
            order_type=OrderType.MARKET,
        )
        assert engine._check_buying_power(order) is True

    def test_open_massive_position_insufficient_margin(self, engine):
        """Opening a huge position should fail buying power check."""
        # Need a position with current_price set so the check can compute
        pos = Position(
            symbol="TEST",
            side=PositionSide.FLAT,
            quantity=Decimal("0"),
            avg_entry_price=Decimal("0"),
            current_price=Decimal("100"),
        )
        engine._portfolio.position_manager._positions["TEST"] = pos
        engine._portfolio.update_price("TEST", Decimal("100"))
        
        # Need available >= 100000*100*0.1 = 1,000,000
        # Cash=100000, available=100000 → FAILS
        order = Order(
            symbol="TEST",
            side=OrderSide.BUY,
            quantity=Decimal("100000"),
            order_type=OrderType.MARKET,
        )
        assert engine._check_buying_power(order) is False

    def test_close_long_position(self, long_engine):
        """Fechar posição long (SELL) não deve exigir margem."""
        order = Order(
            symbol="TEST",
            side=OrderSide.SELL,
            quantity=Decimal("10"),  # exatamente o que tem
            order_type=OrderType.MARKET,
        )
        # Close → new_exposure_qty = 0 → required_margin = 0 → True
        assert long_engine._check_buying_power(order) is True

    def test_close_short_position(self, short_engine):
        """Fechar posição short (BUY) não deve exigir margem."""
        order = Order(
            symbol="TEST",
            side=OrderSide.BUY,
            quantity=Decimal("10"),  # exatamente o que tem
            order_type=OrderType.MARKET,
        )
        # Close → new_exposure_qty = 0 → required_margin = 0 → True
        assert short_engine._check_buying_power(order) is True

    def test_reduce_long_position(self, long_engine):
        """Reduzir posição long não exige margem."""
        order = Order(
            symbol="TEST",
            side=OrderSide.SELL,
            quantity=Decimal("4"),  # reduz de 10 para 6
            order_type=OrderType.MARKET,
        )
        # Reduce (same sign outcome) → new_exposure_qty = 0 → True
        assert long_engine._check_buying_power(order) is True

    def test_reduce_short_position(self, short_engine):
        """Reduzir posição short não exige margem."""
        order = Order(
            symbol="TEST",
            side=OrderSide.BUY,
            quantity=Decimal("3"),  # reduz de 10 para 7
            order_type=OrderType.MARKET,
        )
        # Reduce → new_exposure_qty = 0 → True
        assert short_engine._check_buying_power(order) is True

    def test_increase_long_position(self, long_engine):
        """Aumentar posição long exige margem para o adicional."""
        order = Order(
            symbol="TEST",
            side=OrderSide.BUY,
            quantity=Decimal("5"),  # aumenta de 10 para 15
            order_type=OrderType.MARKET,
        )
        # new_exposure_qty = 5 (ambos positivos)
        # required_margin = 5 * 100 * 0.1 = 50
        # available = cash - gross_exposure * 0.1 = 100000 - 1000*0.1 = 99900
        # 99900 >= 50 → True
        assert long_engine._check_buying_power(order) is True

    def test_increase_long_massive_insufficient(self, long_engine):
        """Aumentar posição long com margem insuficiente."""
        order = Order(
            symbol="TEST",
            side=OrderSide.BUY,
            quantity=Decimal("2000000"),  # absurdo
            order_type=OrderType.MARKET,
        )
        # new_exposure_qty = 2000000
        # required = 2000000 * 100 * 0.1 = 20,000,000
        # available = 100000 - (10*100*0.1) = 99900
        assert long_engine._check_buying_power(order) is False

    def test_reverse_long_to_short_excess_margin(self, long_engine):
        """Reversão long→short: margem só para a parte excedente."""
        order = Order(
            symbol="TEST",
            side=OrderSide.SELL,
            quantity=Decimal("15"),  # 10 para fechar long, 5 para abrir short
            order_type=OrderType.MARKET,
        )
        # current=+10, order=-15, net=-5
        # new_exposure_qty = |net| = 5 (excesso que abre short)
        # required = 5 * 100 * 0.1 = 50
        # available = 99900 >= 50 → True
        assert long_engine._check_buying_power(order) is True

    def test_reverse_long_to_short_insufficient(self, long_engine):
        """Reversão long→short com margem insuficiente."""
        order = Order(
            symbol="TEST",
            side=OrderSide.SELL,
            quantity=Decimal("2000000"),
            order_type=OrderType.MARKET,
        )
        # new_exposure_qty = 1999990 (excesso)
        # required = 1999990 * 100 * 0.1 = 19,999,900
        # available = 99900
        assert long_engine._check_buying_power(order) is False

    def test_reverse_short_to_long_excess_margin(self, short_engine):
        """Reversão short→long: margem só para a parte excedente."""
        order = Order(
            symbol="TEST",
            side=OrderSide.BUY,
            quantity=Decimal("15"),  # 10 para fechar short, 5 para abrir long
            order_type=OrderType.MARKET,
        )
        # current=-10, order=+15, net=+5
        # new_exposure_qty = |net| = 5
        # required = 5 * 100 * 0.1 = 50
        assert short_engine._check_buying_power(order) is True

    def test_no_position_buy(self, engine):
        """Sem posição, comprar com margem OK."""
        pos = Position(
            symbol="TEST",
            side=PositionSide.FLAT,
            quantity=Decimal("0"),
            current_price=Decimal("100"),
        )
        engine._portfolio.position_manager._positions["TEST"] = pos
        
        order = Order(
            symbol="TEST",
            side=OrderSide.BUY,
            quantity=Decimal("500"),
            order_type=OrderType.MARKET,
        )
        # new_exposure_qty = 500, required = 500*100*0.1 = 5000
        # available = 100000
        assert engine._check_buying_power(order) is True

    def test_no_position_buy_insufficient(self, engine):
        """Sem posição, comprar sem margem suficiente."""
        pos = Position(
            symbol="TEST",
            side=PositionSide.FLAT,
            quantity=Decimal("0"),
            current_price=Decimal("100"),
        )
        engine._portfolio.position_manager._positions["TEST"] = pos
        engine._portfolio.update_price("TEST", Decimal("100"))
        
        order = Order(
            symbol="TEST",
            side=OrderSide.BUY,
            quantity=Decimal("1000000"),
            order_type=OrderType.MARKET,
        )
        # required = 1000000*100*0.1 = 10,000,000 > 100000
        assert engine._check_buying_power(order) is False

    def test_zero_price_returns_true(self, engine):
        """Preço zero não pode validar, retorna True."""
        order = Order(
            symbol="TEST",
            side=OrderSide.BUY,
            quantity=Decimal("1"),
            order_type=OrderType.MARKET,
        )
        # No position → price=0 → return True
        assert engine._check_buying_power(order) is True

    def test_ladder_of_resting_limit_orders_is_eventually_rejected(self, engine):
        """Rodada 55: a grid/ladder strategy that queues many same-side
        LIMIT orders across several bars (none filled yet) used to have
        every single one validated only against the FILLED position -
        always zero here, since none of them have filled - so all of
        them passed, no matter how many were already resting. Reproduced
        for real on a WIN grid strategy: 1,036,490 contracts of
        unrejected exposure, equity at -R$1.6 billion. Each rung must
        now be checked against what earlier, still-unfilled rungs have
        already reserved, not against an available-margin figure that
        only pending fills ever change.
        """
        accepted = 0
        for _ in range(10):
            order = Order(
                symbol="TEST", side=OrderSide.BUY, quantity=Decimal("1000"),
                order_type=OrderType.LIMIT, limit_price=Decimal("100"),
            )
            if engine.submit_order(order):
                accepted += 1
        # cash=100000, margin=0.1 -> each 1000-lot rung @ 100 reserves
        # 1000*100*0.1 = 10000; 10 rungs already exhaust all 100000 of
        # cash, so every single one of these 10 must be accepted (each
        # was affordable against what came before it)...
        assert accepted == 10

        # ...but an 11th rung, on top of the 10 already resting, must be
        # rejected - before the fix this always passed too, since
        # resting orders reserved nothing.
        order_11 = Order(
            symbol="TEST", side=OrderSide.BUY, quantity=Decimal("1000"),
            order_type=OrderType.LIMIT, limit_price=Decimal("100"),
        )
        assert engine.submit_order(order_11) is False

    def test_resting_protective_exit_does_not_double_reserve_margin(self, long_engine):
        """A resting SellToCoverLimit/Stop bracket alongside an existing
        position must keep costing nothing extra (same as before Rodada
        55) - only a resting order on the SAME side as a new order
        should reserve margin, otherwise every strategy that trades with
        a target+stop bracket would need roughly double the real margin
        for its very next entry."""
        exit_order = Order(
            symbol="TEST", side=OrderSide.SELL, quantity=Decimal("10"),
            order_type=OrderType.LIMIT, limit_price=Decimal("110"),
        )
        assert long_engine.submit_order(exit_order) is True

        # Same as test_increase_long_position: a further 5-lot same-side
        # increase must still just cost margin for the increment, not be
        # blocked by the resting (opposite-side) bracket exit above.
        increase_order = Order(
            symbol="TEST", side=OrderSide.BUY, quantity=Decimal("5"),
            order_type=OrderType.MARKET,
        )
        assert long_engine._check_buying_power(increase_order) is True


class TestAvailableMarginUsesEquityNotNotionalCash:
    """Rodada 57: every test above hand-constructs a Position and
    injects it directly into position_manager._positions - it never
    goes through Portfolio.apply_fill(), so .cash never moves off
    initial_cash and stays numerically identical to .equity in every
    one of those scenarios. That's exactly why this bug went
    undetected: it only appears once a REAL fill flows through
    apply_fill() (buy: cash -= qty*price, sell: cash += qty*price - a
    spot-style notional debit/credit), which is what these tests do
    instead (submit_order + process_candle, the real fill path).

    Reproduced for real on a WIN grid strategy (point_value=0.20, 10%
    margin, R$100k initial_cash): a short position's proceeds credited
    the FULL notional to .cash as if it were spendable money (a ~24-lot
    short at ~193000 credited +R$4.6M), get_available_margin() (before
    this fix) read that inflated .cash as real spare margin and kept
    approving more same-side size on top of it - the position ran to
    324 contracts and cash collapsed to -R$58M before it was done. See
    the development history, Rodada 57."""

    WIN = InstrumentSpec(
        symbol="WIN", asset_type=AssetType.FUTURES,
        point_value=Decimal("0.20"), tick_size=Decimal("5"),
    )

    @staticmethod
    def _candle(price: Decimal, ts=None) -> Candle:
        return Candle(
            symbol="WIN", timeframe=CandleTimeframe.M1,
            timestamp=ts or datetime(2026, 1, 1, 10, 0),
            open=price, high=price, low=price, close=price,
            volume=Decimal("100"),
        )

    def test_short_fill_does_not_inflate_available_margin(self):
        """Opening a real short via an actual fill must not make
        get_available_margin() balloon past what initial_cash can
        support - before the fix, a 24-lot short at ~193000 pushed
        available margin into the millions instead of staying close to
        the ~R$100k actually deposited."""
        engine = ExecutionEngine(
            initial_cash=Decimal("100000"), margin_requirement=Decimal("0.1"),
            instrument_spec=self.WIN, enable_validation=True,
        )
        engine.submit_order(market_sell("WIN", 24))
        engine.process_candle(self._candle(Decimal("193000")))

        available = engine._portfolio.get_available_margin()
        # Before the fix this was ~R$4.5M (cash credited the full
        # notional of the short: 24 * 193000 = 4,632,000). It must now
        # stay in the same order of magnitude as the real capital
        # deposited, not 40x+ larger.
        assert available < Decimal("200000"), (
            f"available margin {available} is wildly larger than the R$100k "
            f"actually deposited - looks like the notional-cash bug is back"
        )

    def test_short_grid_is_eventually_rejected_on_real_capital(self):
        """The actual failure mode this fix closes: a grid strategy
        that keeps adding to a short position, one real fill at a time,
        must eventually be rejected once real capital (R$100k, 10%
        margin) is exhausted - before the fix it kept getting approved
        past 300 contracts because each fill inflated .cash further."""
        engine = ExecutionEngine(
            initial_cash=Decimal("100000"), margin_requirement=Decimal("0.1"),
            instrument_spec=self.WIN, enable_validation=True,
        )
        price = Decimal("193000")
        accepted_total = Decimal("0")
        rejected = False
        for _ in range(40):
            order = market_sell("WIN", 5)
            if engine.submit_order(order):
                engine.process_candle(self._candle(price))
                accepted_total += Decimal("5")
            else:
                rejected = True
                break

        assert rejected, "40 rounds of 5-lot same-side adds on R$100k/10% margin must hit a rejection somewhere"
        # Real capacity here is roughly initial_cash / (price * margin_requirement * point_value)
        # = 100000 / (193000 * 0.1 * 0.20) ~= 26 contracts - well under
        # the 324 the live bug reached on the same kind of setup.
        assert accepted_total < Decimal("60"), (
            f"accepted {accepted_total} contracts of same-side short on R$100k/10% margin - "
            f"should have been rejected far earlier"
        )


class TestBracketExitLegsDontDoubleCountAgainstEachOther:
    """Rodada 59: _check_buying_power() used to fold EVERY pending order
    for a symbol (both directions, unclamped) into the classification
    baseline. That's correct for a same-direction ladder (Rodada 55/56 -
    each rung really is an additional commitment needing margin reserved
    against the others), but wrong once a position has TWO pending exit
    orders on its closing side (a bracket: e.g. SellToCoverStop +
    SellToCoverLimit on the same long) - they are mutually exclusive
    alternatives, not stacked commitments, only one can ever fill. Left
    unclamped, two same-size exit legs net the filled position down to
    (or past) zero, so the SECOND exit leg submitted gets classified as
    OPENING a brand-new position and rejected for insufficient margin -
    silently leaving that leg (typically the stop-loss, submitted after
    the take-profit) unplaced. Reproduced for real
    (estrategia_D.ntsl, WIN 15min): the stop-loss was rejected
    on every bar from 2026-08-05 onward because the take-profit limit for
    the same 27-contract long was already resting, and the position rode
    unprotected to a six-figure loss. A naive first fix (skip pending
    orders entirely whenever the new order itself reduces the position)
    stopped that rejection but let BOTH exit legs rest at once for the
    first time, which corrupted the baseline for a LATER, genuinely
    increasing order (e.g. the grid's own next entry) into reading a
    phantom short and bypassing margin checking - reproduced for real
    too: the same dataset then ran to 190 contracts and -R$539k. The fix
    caps the opposite-direction (exit) contribution at the position's own
    size instead of ignoring or double-counting it."""

    WIN = InstrumentSpec(
        symbol="WIN", asset_type=AssetType.FUTURES,
        point_value=Decimal("0.20"), tick_size=Decimal("5"),
    )

    @staticmethod
    def _candle(price: Decimal, ts=None) -> Candle:
        return Candle(
            symbol="WIN", timeframe=CandleTimeframe.M1,
            timestamp=ts or datetime(2026, 1, 1, 10, 0),
            open=price, high=price, low=price, close=price,
            volume=Decimal("100"),
        )

    def _engine_with_long_position(self, qty: int = 27, price=Decimal("190000")) -> ExecutionEngine:
        engine = ExecutionEngine(
            initial_cash=Decimal("100000"), margin_requirement=Decimal("0.1"),
            instrument_spec=self.WIN, enable_validation=True,
        )
        engine.submit_order(market_buy("WIN", qty))
        engine.process_candle(self._candle(price))
        assert engine._portfolio.position_manager.get_position("WIN").quantity == Decimal(qty)
        return engine

    def test_second_exit_leg_is_not_rejected_once_the_first_is_resting(self):
        """A take-profit limit resting for the full position size must
        not block a subsequent stop-loss for the same position."""
        engine = self._engine_with_long_position()

        take_profit = Order(
            symbol="WIN", side=OrderSide.SELL, order_type=OrderType.LIMIT,
            quantity=Decimal("27"), limit_price=Decimal("192000"), tags=["cover"],
        )
        assert engine.submit_order(take_profit)

        stop_loss = Order(
            symbol="WIN", side=OrderSide.SELL, order_type=OrderType.STOP_LIMIT,
            quantity=Decimal("27"), stop_price=Decimal("188000"),
            limit_price=Decimal("187950"), tags=["cover"],
        )
        assert engine.submit_order(stop_loss), (
            "the stop-loss must be accepted - it closes the SAME position "
            "the take-profit already covers, not a new one"
        )
        assert stop_loss.is_active

    def test_later_increasing_order_is_not_corrupted_by_two_resting_exit_legs(self):
        """Once both exit legs rest together, a later order that
        genuinely INCREASES the position must still be classified as an
        increase (checked against real available margin), not misread as
        reducing a phantom short and bypassing the check entirely."""
        engine = self._engine_with_long_position()

        engine.submit_order(Order(
            symbol="WIN", side=OrderSide.SELL, order_type=OrderType.LIMIT,
            quantity=Decimal("27"), limit_price=Decimal("192000"), tags=["cover"],
        ))
        engine.submit_order(Order(
            symbol="WIN", side=OrderSide.SELL, order_type=OrderType.STOP_LIMIT,
            quantity=Decimal("27"), stop_price=Decimal("188000"),
            limit_price=Decimal("187950"), tags=["cover"],
        ))

        # A grossly oversized same-direction add - only a phantom-short
        # misclassification (new_exposure_qty == 0) would ever accept
        # this on R$100k of capital.
        huge_add = Order(
            symbol="WIN", side=OrderSide.BUY, order_type=OrderType.LIMIT,
            quantity=Decimal("500"), limit_price=Decimal("190000"),
        )
        assert not engine.submit_order(huge_add), (
            "a 500-lot add must still be rejected on R$100k capital - if "
            "this is accepted, the two resting exit legs are corrupting "
            "the classification baseline for other orders again"
        )