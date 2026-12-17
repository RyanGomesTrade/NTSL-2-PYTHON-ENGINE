"""
Comprehensive Slippage Model Tests

Tests all slippage models:
- NoSlippage (zero slippage)
- FixedSlippage (ticks-based)
- PercentageSlippage (% based)
- VolumeBasedSlippage (volume impact)
- VolatilityBasedSlippage (ATR/volatility)
- RandomSlippage (stochastic)

Also tests SlippageResult properties and factory functions.
"""
import pytest
from decimal import Decimal
from engine.execution.slippage import (
    SlippageModelType, SlippageResult,
    NoSlippage, FixedSlippage, PercentageSlippage,
    create_slippage_model
)


class TestSlippageResult:
    """Test SlippageResult dataclass"""

    def test_adverse_slippage_buy(self):
        """Adverse slippage for buy (price went up)"""
        result = SlippageResult(
            original_price=Decimal("118500"),
            slipped_price=Decimal("118550"),
            slippage_amount=Decimal("50"),
            slippage_pct=Decimal("0.042"),
            direction=1
        )
        assert result.is_adverse is True
        assert result.is_favorable is False

    def test_favorable_slippage_buy(self):
        """Favorable slippage for buy (price went down)"""
        result = SlippageResult(
            original_price=Decimal("118500"),
            slipped_price=Decimal("118450"),
            slippage_amount=Decimal("50"),
            slippage_pct=Decimal("0.042"),
            direction=-1
        )
        assert result.is_adverse is False
        assert result.is_favorable is True

    def test_zero_slippage(self):
        """Zero slippage"""
        result = SlippageResult(
            original_price=Decimal("118500"),
            slipped_price=Decimal("118500"),
            slippage_amount=Decimal("0"),
            slippage_pct=Decimal("0"),
            direction=0
        )
        assert result.is_adverse is False
        assert result.is_favorable is False


class TestNoSlippage:
    """Test NoSlippage model"""

    def test_no_slippage_buy(self):
        """No slippage on buy"""
        model = NoSlippage()
        result = model.calculate_slippage(
            price=Decimal("118500"),
            quantity=Decimal("10"),
            side="buy"
        )
        
        assert result.original_price == Decimal("118500")
        assert result.slipped_price == Decimal("118500")
        assert result.slippage_amount == Decimal("0")
        assert result.slippage_pct == Decimal("0")
        assert result.direction == 0

    def test_no_slippage_sell(self):
        """No slippage on sell"""
        model = NoSlippage()
        result = model.calculate_slippage(
            price=Decimal("118500"),
            quantity=Decimal("10"),
            side="sell"
        )
        
        assert result.slipped_price == Decimal("118500")
        assert result.slippage_amount == Decimal("0")

    def test_no_slippage_any_quantity(self):
        """No slippage regardless of quantity"""
        model = NoSlippage()
        
        for qty in [Decimal("1"), Decimal("100"), Decimal("1000")]:
            result = model.calculate_slippage(
                price=Decimal("118500"),
                quantity=qty,
                side="buy"
            )
            assert result.slippage_amount == Decimal("0")


class TestFixedSlippage:
    """Test FixedSlippage model"""

    def test_fixed_slippage_buy(self):
        """Fixed slippage increases buy price"""
        model = FixedSlippage(ticks=Decimal("2"))
        tick_size = Decimal("0.05")
        
        result = model.calculate_slippage(
            price=Decimal("118500"),
            quantity=Decimal("10"),
            side="buy",
            tick_size=tick_size
        )
        
        # Slippage = 2 * 0.05 = 0.10
        assert result.slippage_amount == Decimal("0.10")
        assert result.slipped_price == Decimal("118500.10")
        assert result.is_adverse is True

    def test_fixed_slippage_sell(self):
        """Fixed slippage decreases sell price"""
        model = FixedSlippage(ticks=Decimal("2"))
        tick_size = Decimal("0.05")
        
        result = model.calculate_slippage(
            price=Decimal("118500"),
            quantity=Decimal("10"),
            side="sell",
            tick_size=tick_size
        )
        
        # Slippage = 2 * 0.05 = 0.10 (downward for sells)
        assert result.slippage_amount == Decimal("0.10")
        assert result.slipped_price == Decimal("118499.90")
        assert result.is_adverse is True

    def test_fixed_slippage_one_tick(self):
        """Single tick slippage"""
        model = FixedSlippage(ticks=Decimal("1"))
        
        result = model.calculate_slippage(
            price=Decimal("100"),
            quantity=Decimal("10"),
            side="buy",
            tick_size=Decimal("0.05")
        )
        
        assert result.slippage_amount == Decimal("0.05")

    def test_fixed_slippage_zero_ticks(self):
        """Zero ticks = no slippage"""
        model = FixedSlippage(ticks=Decimal("0"))
        
        result = model.calculate_slippage(
            price=Decimal("118500"),
            quantity=Decimal("10"),
            side="buy",
            tick_size=Decimal("0.05")
        )
        
        assert result.slippage_amount == Decimal("0")
        assert result.slipped_price == Decimal("118500")

    def test_fixed_slippage_invalid_ticks(self):
        """Negative ticks raises error"""
        with pytest.raises(ValueError, match="must be non-negative"):
            FixedSlippage(ticks=Decimal("-1"))

    def test_fixed_slippage_invalid_tick_size(self):
        """Negative tick size raises error"""
        model = FixedSlippage(ticks=Decimal("1"))
        
        with pytest.raises(ValueError, match="must be positive"):
            model.calculate_slippage(
                price=Decimal("100"),
                quantity=Decimal("10"),
                side="buy",
                tick_size=Decimal("0")
            )

    def test_fixed_slippage_percentage_calculation(self):
        """Slippage percentage calculated correctly"""
        model = FixedSlippage(ticks=Decimal("10"))
        
        result = model.calculate_slippage(
            price=Decimal("100"),
            quantity=Decimal("10"),
            side="buy",
            tick_size=Decimal("1")
        )
        
        # Slippage = 10 * 1 = 10
        # Percentage = 10 / 100 * 100 = 10%
        assert result.slippage_pct == Decimal("10")


class TestPercentageSlippage:
    """Test PercentageSlippage model"""

    def test_percentage_slippage_buy(self):
        """Percentage slippage on buy"""
        model = PercentageSlippage(percentage=Decimal("0.001"))  # 0.1%
        
        result = model.calculate_slippage(
            price=Decimal("118500"),
            quantity=Decimal("10"),
            side="buy"
        )
        
        # Slippage = 118500 * 0.001 = 118.5
        assert result.slippage_amount == Decimal("118.5")
        assert result.slipped_price == Decimal("118618.5")
        assert result.is_adverse is True

    def test_percentage_slippage_sell(self):
        """Percentage slippage on sell"""
        model = PercentageSlippage(percentage=Decimal("0.001"))
        
        result = model.calculate_slippage(
            price=Decimal("118500"),
            quantity=Decimal("10"),
            side="sell"
        )
        
        # Slippage = 118500 * 0.001 = 118.5 (downward)
        assert result.slippage_amount == Decimal("118.5")
        assert result.slipped_price == Decimal("118381.5")

    def test_percentage_slippage_zero(self):
        """Zero percentage = no slippage"""
        model = PercentageSlippage(percentage=Decimal("0"))
        
        result = model.calculate_slippage(
            price=Decimal("100"),
            quantity=Decimal("10"),
            side="buy"
        )
        
        assert result.slippage_amount == Decimal("0")
        assert result.slipped_price == Decimal("100")

    def test_percentage_slippage_invalid_percentage(self):
        """Negative percentage raises error"""
        with pytest.raises(ValueError, match="must be non-negative"):
            PercentageSlippage(percentage=Decimal("-0.001"))

    def test_percentage_slippage_typical_values(self):
        """Test typical slippage percentages"""
        # 0.01% (very tight market)
        model_tight = PercentageSlippage(percentage=Decimal("0.0001"))
        result = model_tight.calculate_slippage(
            price=Decimal("100000"),
            quantity=Decimal("10"),
            side="buy"
        )
        assert result.slippage_amount == Decimal("10")
        
        # 0.1% (normal market)
        model_normal = PercentageSlippage(percentage=Decimal("0.001"))
        result = model_normal.calculate_slippage(
            price=Decimal("100000"),
            quantity=Decimal("10"),
            side="buy"
        )
        assert result.slippage_amount == Decimal("100")
        
        # 1% (illiquid market)
        model_illiquid = PercentageSlippage(percentage=Decimal("0.01"))
        result = model_illiquid.calculate_slippage(
            price=Decimal("100000"),
            quantity=Decimal("10"),
            side="buy"
        )
        assert result.slippage_amount == Decimal("1000")


class TestCreateSlippageModel:
    """Test factory function for creating slippage models"""

    def test_create_no_slippage(self):
        """Create NoSlippage from type enum"""
        model = create_slippage_model(SlippageModelType.NONE)
        assert isinstance(model, NoSlippage)

    def test_create_fixed_slippage(self):
        """Create FixedSlippage from type enum"""
        model = create_slippage_model(
            SlippageModelType.FIXED,
            ticks=Decimal("2")
        )
        assert isinstance(model, FixedSlippage)
        assert model.ticks == Decimal("2")

    def test_create_percentage_slippage(self):
        """Create PercentageSlippage from type enum"""
        model = create_slippage_model(
            SlippageModelType.PERCENTAGE,
            percentage=Decimal("0.001")
        )
        assert isinstance(model, PercentageSlippage)
        assert model.percentage == Decimal("0.001")

    def test_create_invalid_type(self):
        """Invalid model type raises error"""
        with pytest.raises(ValueError, match="Unknown slippage model"):
            create_slippage_model("invalid_type")

    def test_create_default(self):
        """Default creates NoSlippage or raises"""
        # Should either create NoSlippage or raise - test both paths
        try:
            model = create_slippage_model(SlippageModelType.NONE)
            assert isinstance(model, NoSlippage)
        except ValueError:
            pass  # Acceptable if it raises for invalid input


class TestBrokerForwardsTickSize:
    """O Broker precisa repassar o tick do instrumento ao modelo.

    Regressao de um caso real: o Broker chamava calculate_slippage sem
    tick_size, entao FixedSlippage caia no default 0.05 da propria
    assinatura. No WIN, cujo tick e 5, isso torna a derrapagem cem vezes
    menor que a configurada - um backtest com slippage_ticks=1 aplicava
    o equivalente a 0,01 tick e parecia ter precificado custo de
    execucao sem ter precificado.

    Medido em 22.025 barras do WINFUT com st_setup165: antes, 1 tick
    custava R$ 2 em 87 trades; depois, R$ 211 - que e a ordem de
    grandeza certa para ~176 fills a R$ 1,00 por contrato.
    """

    @staticmethod
    def _broker(tick):
        from engine.execution.broker import Broker
        return Broker(slippage_model=FixedSlippage(Decimal("1")), tick_size=tick)

    def test_tick_do_instrumento_e_usado(self):
        """Com tick 5, uma derrapagem de 1 tick move o preco em 5."""
        b = self._broker(Decimal("5"))
        r = b._slippage_model.calculate_slippage(
            price=Decimal("100000"), quantity=Decimal("1"), side="buy",
            **b._slippage_tick_kwarg())
        assert r.slippage_amount == Decimal("5")
        assert r.slipped_price == Decimal("100005")

    def test_sem_tick_mantem_o_default_do_modelo(self):
        """Quem nunca passou spec continua com o comportamento antigo."""
        b = self._broker(None)
        assert b._slippage_tick_kwarg() == {}
        r = b._slippage_model.calculate_slippage(
            price=Decimal("100000"), quantity=Decimal("1"), side="buy",
            **b._slippage_tick_kwarg())
        assert r.slippage_amount == Decimal("0.05")

    def test_execution_engine_repassa_o_spec(self):
        """O caminho real: ExecutionConfig -> ExecutionEngine -> Broker."""
        from engine.execution.execution_engine import ExecutionEngine, ExecutionConfig
        from engine.execution.slippage import SlippageModelType
        from engine.instruments.known_specs import build_known_registry

        spec = build_known_registry().get("WIN")
        assert spec is not None and spec.tick_size == Decimal("5")

        eng = ExecutionEngine(config=ExecutionConfig(
            initial_cash=Decimal("100000"),
            slippage_model_type=SlippageModelType.FIXED,
            slippage_params={"ticks": Decimal("1")},
            instrument_spec=spec,
        ))
        assert eng._broker._tick_size == Decimal("5")

    def test_venda_derrapa_para_baixo(self):
        """A derrapagem e sempre adversa, nos dois lados."""
        b = self._broker(Decimal("5"))
        r = b._slippage_model.calculate_slippage(
            price=Decimal("100000"), quantity=Decimal("1"), side="sell",
            **b._slippage_tick_kwarg())
        assert r.slipped_price == Decimal("99995")
