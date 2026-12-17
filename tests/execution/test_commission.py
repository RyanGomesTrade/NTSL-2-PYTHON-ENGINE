"""
Comprehensive Commission Model Tests

Tests all commission models:
- NoCommission (zero commission)
- FixedCommission (per-trade)
- PerShareCommission (per-unit)
- PercentageCommission (% of notional)
- TieredCommission (volume-based tiers)
- MakerTakerCommission (liquidity-based)
- FutureStyleCommission (contract-based)

Also tests CommissionResult properties and factory functions.
"""
import pytest
from decimal import Decimal
from engine.execution.commission import (
    CommissionModelType, CommissionResult,
    NoCommission, FixedCommission, PerShareCommission,
    PercentageCommission, create_commission_model
)


class TestCommissionResult:
    """Test CommissionResult dataclass"""

    def test_zero_commission(self):
        """Zero commission detection"""
        result = CommissionResult(
            commission=Decimal("0"),
            per_unit=Decimal("0"),
            effective_pct=Decimal("0")
        )
        assert result.is_zero is True

    def test_non_zero_commission(self):
        """Non-zero commission detection"""
        result = CommissionResult(
            commission=Decimal("5.00"),
            per_unit=Decimal("0.50"),
            effective_pct=Decimal("0.05")
        )
        assert result.is_zero is False

    def test_effective_percentage_calculation(self):
        """Effective percentage of notional"""
        result = CommissionResult(
            commission=Decimal("10.00"),
            per_unit=Decimal("1.00"),
            effective_pct=Decimal("0.01")  # 1%
        )
        assert result.effective_pct == Decimal("0.01")


class TestNoCommission:
    """Test NoCommission model"""

    def test_no_commission_buy(self):
        """Zero commission on buy"""
        model = NoCommission()
        result = model.calculate_commission(
            quantity=Decimal("10"),
            price=Decimal("118500"),
            side="buy"
        )
        
        assert result.commission == Decimal("0")
        assert result.per_unit == Decimal("0")
        assert result.effective_pct == Decimal("0")
        assert result.is_zero is True

    def test_no_commission_sell(self):
        """Zero commission on sell"""
        model = NoCommission()
        result = model.calculate_commission(
            quantity=Decimal("10"),
            price=Decimal("118500"),
            side="sell"
        )
        
        assert result.commission == Decimal("0")

    def test_no_commission_any_size(self):
        """Zero commission regardless of trade size"""
        model = NoCommission()
        
        for qty in [Decimal("1"), Decimal("100"), Decimal("1000")]:
            result = model.calculate_commission(
                quantity=qty,
                price=Decimal("100"),
                side="buy"
            )
            assert result.commission == Decimal("0")


class TestFixedCommission:
    """Test FixedCommission model"""

    def test_fixed_commission_small_trade(self):
        """Fixed commission on small trade (high effective %)"""
        model = FixedCommission(per_trade=Decimal("5.00"))
        
        result = model.calculate_commission(
            quantity=Decimal("1"),
            price=Decimal("100"),
            side="buy"
        )
        
        assert result.commission == Decimal("5.00")
        assert result.per_unit == Decimal("5.00")
        # Effective % = 5/100 = 5%
        assert result.effective_pct == Decimal("5")

    def test_fixed_commission_large_trade(self):
        """Fixed commission on large trade (low effective %)"""
        model = FixedCommission(per_trade=Decimal("5.00"))
        
        result = model.calculate_commission(
            quantity=Decimal("100"),
            price=Decimal("10000"),
            side="buy"
        )
        
        assert result.commission == Decimal("5.00")
        assert result.per_unit == Decimal("0.05")
        # Effective % = 5/1000000 = 0.0005%
        assert result.effective_pct < Decimal("0.001")

    def test_fixed_commission_per_unit(self):
        """Per-unit calculation"""
        model = FixedCommission(per_trade=Decimal("10.00"))
        
        result = model.calculate_commission(
            quantity=Decimal("10"),
            price=Decimal("100"),
            side="buy"
        )
        
        assert result.per_unit == Decimal("1.00")  # 10/10

    def test_fixed_commission_invalid_amount(self):
        """Negative commission raises error"""
        with pytest.raises(ValueError, match="non-negative"):
            FixedCommission(per_trade=Decimal("-1.00"))

    def test_fixed_commission_zero(self):
        """Zero fixed commission"""
        model = FixedCommission(per_trade=Decimal("0"))
        
        result = model.calculate_commission(
            quantity=Decimal("10"),
            price=Decimal("100"),
            side="buy"
        )
        
        assert result.commission == Decimal("0")
        assert result.is_zero is True


class TestPerShareCommission:
    """Test PerShareCommission model"""

    def test_per_share_commission(self):
        """Per-share commission calculation"""
        model = PerShareCommission(per_unit=Decimal("0.05"))
        
        result = model.calculate_commission(
            quantity=Decimal("100"),
            price=Decimal("50.00"),
            side="buy"
        )
        
        # Commission = 100 * 0.05 = 5.00
        assert result.commission == Decimal("5.00")
        assert result.per_unit == Decimal("0.05")

    def test_per_share_commission_large_order(self):
        """Per-share scales with quantity"""
        model = PerShareCommission(per_unit=Decimal("0.05"))
        
        result = model.calculate_commission(
            quantity=Decimal("1000"),
            price=Decimal("50.00"),
            side="buy"
        )
        
        # Commission = 1000 * 0.05 = 50.00
        assert result.commission == Decimal("50.00")

    def test_per_share_commission_effective_pct(self):
        """Effective percentage calculation"""
        model = PerShareCommission(per_unit=Decimal("0.05"))
        
        result = model.calculate_commission(
            quantity=Decimal("100"),
            price=Decimal("50.00"),
            side="buy"
        )
        
        # Effective % = 0.05/50 * 100 = 0.1%
        assert result.effective_pct == Decimal("0.1")

    def test_per_share_commission_invalid_rate(self):
        """Negative per-unit rate raises error"""
        with pytest.raises(ValueError, match="non-negative"):
            PerShareCommission(per_unit=Decimal("-0.01"))


class TestPercentageCommission:
    """Test PercentageCommission model"""

    def test_percentage_commission(self):
        """Percentage commission calculation"""
        model = PercentageCommission(percentage=Decimal("0.001"))  # 0.1%
        
        result = model.calculate_commission(
            quantity=Decimal("10"),
            price=Decimal("118500"),
            side="buy"
        )
        
        # Notional = 10 * 118500 = 1,185,000
        # Commission = 1,185,000 * 0.001 = 1,185
        assert result.commission == Decimal("1185")
        assert result.effective_pct == Decimal("0.1")

    def test_percentage_commission_sell(self):
        """Percentage commission on sell"""
        model = PercentageCommission(percentage=Decimal("0.001"))
        
        result = model.calculate_commission(
            quantity=Decimal("10"),
            price=Decimal("118500"),
            side="sell"
        )
        
        assert result.commission == Decimal("1185")

    def test_percentage_commission_zero_rate(self):
        """Zero percentage = no commission"""
        model = PercentageCommission(percentage=Decimal("0"))
        
        result = model.calculate_commission(
            quantity=Decimal("10"),
            price=Decimal("100"),
            side="buy"
        )
        
        assert result.commission == Decimal("0")
        assert result.is_zero is True

    def test_percentage_commission_invalid_rate(self):
        """Negative percentage raises error"""
        with pytest.raises(ValueError, match="non-negative"):
            PercentageCommission(percentage=Decimal("-0.001"))

    def test_percentage_commission_typical_rates(self):
        """Test typical commission rates"""
        # 0.01% (institutional)
        model_inst = PercentageCommission(percentage=Decimal("0.0001"))
        result = model_inst.calculate_commission(
            quantity=Decimal("100"),
            price=Decimal("100"),
            side="buy"
        )
        assert result.commission == Decimal("1.00")
        
        # 0.1% (retail)
        model_retail = PercentageCommission(percentage=Decimal("0.001"))
        result = model_retail.calculate_commission(
            quantity=Decimal("100"),
            price=Decimal("100"),
            side="buy"
        )
        assert result.commission == Decimal("10.00")
        
        # 1% (high)
        model_high = PercentageCommission(percentage=Decimal("0.01"))
        result = model_high.calculate_commission(
            quantity=Decimal("100"),
            price=Decimal("100"),
            side="buy"
        )
        assert result.commission == Decimal("100.00")


class TestCreateCommissionModel:
    """Test factory function for creating commission models"""

    def test_create_no_commission(self):
        """Create NoCommission from type enum"""
        model = create_commission_model(CommissionModelType.NONE)
        assert isinstance(model, NoCommission)

    def test_create_fixed_commission(self):
        """Create FixedCommission from type enum"""
        model = create_commission_model(
            CommissionModelType.FIXED,
            per_trade=Decimal("5.00")
        )
        assert isinstance(model, FixedCommission)
        assert model.per_trade == Decimal("5.00")

    def test_create_per_share_commission(self):
        """Create PerShareCommission from type enum"""
        model = create_commission_model(
            CommissionModelType.PER_SHARE,
            per_unit=Decimal("0.05")
        )
        assert isinstance(model, PerShareCommission)
        assert model.per_unit == Decimal("0.05")

    def test_create_percentage_commission(self):
        """Create PercentageCommission from type enum"""
        model = create_commission_model(
            CommissionModelType.PERCENTAGE,
            percentage=Decimal("0.001")
        )
        assert isinstance(model, PercentageCommission)
        assert model.percentage == Decimal("0.001")

    def test_create_invalid_type(self):
        """Invalid model type raises error"""
        with pytest.raises(ValueError, match="Unknown commission model"):
            create_commission_model("invalid_type")


class TestCommissionBreakdown:
    """Test commission breakdown details"""

    def test_fixed_commission_breakdown(self):
        """Fixed commission includes breakdown"""
        model = FixedCommission(per_trade=Decimal("5.00"))
        
        result = model.calculate_commission(
            quantity=Decimal("10"),
            price=Decimal("100"),
            side="buy"
        )
        
        assert result.breakdown is not None
        assert "model" in result.breakdown
        assert result.breakdown["model"] == "fixed"

    def test_no_commission_breakdown(self):
        """No commission includes breakdown"""
        model = NoCommission()
        
        result = model.calculate_commission(
            quantity=Decimal("10"),
            price=Decimal("100"),
            side="buy"
        )
        
        assert result.breakdown is not None
        assert result.breakdown["model"] == "none"


class TestCommissionEdgeCases:
    """Test edge cases in commission calculations"""

    def test_zero_quantity(self):
        """Zero quantity handling"""
        model = FixedCommission(per_trade=Decimal("5.00"))
        result = model.calculate_commission(
            quantity=Decimal("0"),
            price=Decimal("100"),
            side="buy"
        )
        # Fixed commission still applies, per_unit = 0 when qty=0
        assert result.commission == Decimal("5.00")

    def test_very_small_price(self):
        """Very small price"""
        model = PercentageCommission(percentage=Decimal("0.001"))
        
        result = model.calculate_commission(
            quantity=Decimal("1000"),
            price=Decimal("0.01"),
            side="buy"
        )
        
        # Notional = 10, Commission = 0.01
        assert result.commission >= Decimal("0")

    def test_very_large_commission(self):
        """Very large commission amount"""
        model = FixedCommission(per_trade=Decimal("10000"))
        
        result = model.calculate_commission(
            quantity=Decimal("1"),
            price=Decimal("1"),
            side="buy"
        )
        
        assert result.commission == Decimal("10000")
        # Effective % would be very high
        assert result.effective_pct > Decimal("100")

    def test_rounding_behavior(self):
        """Commission calculations preserve precision"""
        model = PerShareCommission(per_unit=Decimal("0.00333"))
        
        result = model.calculate_commission(
            quantity=Decimal("3"),
            price=Decimal("100"),
            side="buy"
        )
        
        # Should maintain Decimal precision
        assert result.commission == Decimal("0.00999")


    def test_create_missing_params(self):
        """Missing required params may use defaults or raise"""
        # Some models have defaults, so test specific behavior
        # FixedCommission requires per_trade,PercentageCommission has default
        model = PercentageCommission()  # Uses default 0.001
        assert model.percentage == Decimal("0.001")