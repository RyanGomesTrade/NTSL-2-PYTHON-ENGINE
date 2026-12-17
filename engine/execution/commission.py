"""
Commission Models

Implements various commission/fee models for realistic trading cost simulation.
Supports per-trade, per-volume, tiered, and maker-taker pricing.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from decimal import Decimal
from typing import Optional, List, Tuple
from enum import Enum


class CommissionModelType(Enum):
    """Available commission model types"""
    NONE = "none"
    FIXED = "fixed"
    PER_SHARE = "per_share"
    PERCENTAGE = "percentage"
    TIERED = "tiered"
    MAKER_TAKER = "maker_taker"
    FUTURE_STYLE = "future_style"


@dataclass
class CommissionResult:
    """
    Result of commission calculation.
    
    Attributes:
        commission: Total commission cost
        per_unit: Commission per contract/share
        effective_pct: Commission as percentage of notional
        breakdown: Detailed breakdown of fee components
    """
    commission: Decimal
    per_unit: Decimal = Decimal("0")
    effective_pct: Decimal = Decimal("0")
    breakdown: dict = None
    
    def __post_init__(self):
        if self.breakdown is None:
            self.breakdown = {}
    
    @property
    def is_zero(self) -> bool:
        """Check if commission is zero"""
        return self.commission == Decimal("0")


class CommissionModel(ABC):
    """Abstract base class for commission models"""
    
    @abstractmethod
    def calculate_commission(
        self,
        quantity: Decimal,
        price: Decimal,
        side: str,
        is_maker: bool = False,
        **kwargs
    ) -> CommissionResult:
        """
        Calculate commission for a trade.
        
        Args:
            quantity: Trade quantity
            price: Trade price
            side: "buy" or "sell"
            is_maker: True if order provided liquidity (maker), False if took liquidity (taker)
            **kwargs: Model-specific parameters
        
        Returns:
            CommissionResult with commission amount and details
        """
        pass


class NoCommission(CommissionModel):
    """
    No commission model.
    
    Zero commission for all trades.
    Useful for testing and baseline comparisons.
    """
    
    def calculate_commission(
        self,
        quantity: Decimal,
        price: Decimal,
        side: str,
        **kwargs
    ) -> CommissionResult:
        return CommissionResult(
            commission=Decimal("0"),
            per_unit=Decimal("0"),
            effective_pct=Decimal("0"),
            breakdown={"model": "none"}
        )


class FixedCommission(CommissionModel):
    """
    Fixed commission per trade.
    
    Charges a fixed amount regardless of trade size.
    
    Example: R$ 5.00 per trade
    """
    
    def __init__(self, per_trade: Decimal = Decimal("5.00")):
        """
        Initialize fixed commission model.
        
        Args:
            per_trade: Fixed commission per trade
        """
        if per_trade < 0:
            raise ValueError("Commission must be non-negative")
        self.per_trade = per_trade
    
    def calculate_commission(
        self,
        quantity: Decimal,
        price: Decimal,
        side: str,
        **kwargs
    ) -> CommissionResult:
        """Calculate fixed commission"""
        notional = quantity * price
        effective_pct = (self.per_trade / notional * Decimal("100")) if notional > 0 else Decimal("0")
        
        return CommissionResult(
            commission=self.per_trade,
            per_unit=self.per_trade / quantity if quantity > 0 else Decimal("0"),
            effective_pct=effective_pct,
            breakdown={"model": "fixed", "per_trade": float(self.per_trade)}
        )


class PerShareCommission(CommissionModel):
    """
    Per-share/per-contract commission.
    
    Charges a fixed amount per unit traded.
    
    Example: R$ 0.05 per contract
    """
    
    def __init__(self, per_unit: Decimal = Decimal("0.05")):
        """
        Initialize per-share commission model.
        
        Args:
            per_unit: Commission per share/contract
        """
        if per_unit < 0:
            raise ValueError("Commission must be non-negative")
        self.per_unit = per_unit
    
    def calculate_commission(
        self,
        quantity: Decimal,
        price: Decimal,
        side: str,
        **kwargs
    ) -> CommissionResult:
        """Calculate per-share commission"""
        commission = self.per_unit * quantity
        notional = quantity * price
        effective_pct = (commission / notional * Decimal("100")) if notional > 0 else Decimal("0")
        
        return CommissionResult(
            commission=commission,
            per_unit=self.per_unit,
            effective_pct=effective_pct,
            breakdown={"model": "per_share", "per_unit": float(self.per_unit)}
        )


class PercentageCommission(CommissionModel):
    """
    Percentage-based commission.
    
    Charges a percentage of the notional trade value.
    
    Example: 0.1% of trade value
    """
    
    def __init__(self, percentage: Decimal = Decimal("0.001")):
        """
        Initialize percentage commission model.
        
        Args:
            percentage: Commission as decimal (0.001 = 0.1%)
        """
        if percentage < 0:
            raise ValueError("Percentage must be non-negative")
        self.percentage = percentage
    
    def calculate_commission(
        self,
        quantity: Decimal,
        price: Decimal,
        side: str,
        **kwargs
    ) -> CommissionResult:
        """Calculate percentage commission"""
        notional = quantity * price
        commission = notional * self.percentage
        
        return CommissionResult(
            commission=commission,
            per_unit=commission / quantity if quantity > 0 else Decimal("0"),
            effective_pct=self.percentage * Decimal("100"),
            breakdown={"model": "percentage", "rate": float(self.percentage)}
        )


class TieredCommission(CommissionModel):
    """
    Tiered volume-based commission.
    
    Different rates for different volume tiers.
    
    Example:
    - 0-100 contracts: R$ 5.00 per contract
    - 101-500 contracts: R$ 4.00 per contract
    - 500+ contracts: R$ 3.00 per contract
    """
    
    def __init__(self, tiers: List[Tuple[Decimal, Decimal]]):
        """
        Initialize tiered commission model.
        
        Args:
            tiers: List of (volume_threshold, per_unit_rate) tuples, sorted by threshold
        
        Example:
            tiers = [
                (Decimal("100"), Decimal("5.00")),   # 0-100: R$ 5.00
                (Decimal("500"), Decimal("4.00")),   # 101-500: R$ 4.00
                (Decimal("999999"), Decimal("3.00")), # 500+: R$ 3.00
            ]
        """
        if not tiers:
            raise ValueError("Tiers cannot be empty")
        
        # Validate tiers are sorted
        for i in range(1, len(tiers)):
            if tiers[i][0] <= tiers[i-1][0]:
                raise ValueError("Tiers must be sorted by volume threshold (ascending)")
        
        self.tiers = tiers
    
    def calculate_commission(
        self,
        quantity: Decimal,
        price: Decimal,
        side: str,
        **kwargs
    ) -> CommissionResult:
        """Calculate tiered commission"""
        # Find applicable tier
        applicable_rate = self.tiers[-1][1]  # Default to highest tier
        
        for threshold, rate in self.tiers:
            if quantity <= threshold:
                applicable_rate = rate
                break
        
        commission = applicable_rate * quantity
        notional = quantity * price
        effective_pct = (commission / notional * Decimal("100")) if notional > 0 else Decimal("0")
        
        return CommissionResult(
            commission=commission,
            per_unit=applicable_rate,
            effective_pct=effective_pct,
            breakdown={
                "model": "tiered",
                "quantity": float(quantity),
                "tier_rate": float(applicable_rate),
                "tier_threshold": float(threshold)
            }
        )


class MakerTakerCommission(CommissionModel):
    """
    Maker-taker pricing model.
    
    Different rates for makers (provide liquidity) and takers (take liquidity).
    Makers often pay less or receive rebates.
    
    Example:
    - Maker: -R$ 0.02 per contract (rebate)
    - Taker: R$ 0.05 per contract
    """
    
    def __init__(
        self,
        maker_rate: Decimal = Decimal("-0.02"),
        taker_rate: Decimal = Decimal("0.05")
    ):
        """
        Initialize maker-taker commission model.
        
        Args:
            maker_rate: Commission for makers (can be negative for rebates)
            taker_rate: Commission for takers
        """
        self.maker_rate = maker_rate
        self.taker_rate = taker_rate
    
    def calculate_commission(
        self,
        quantity: Decimal,
        price: Decimal,
        side: str,
        is_maker: bool = False,
        **kwargs
    ) -> CommissionResult:
        """Calculate maker-taker commission"""
        if is_maker:
            rate = self.maker_rate
            liquidity_type = "maker"
        else:
            rate = self.taker_rate
            liquidity_type = "taker"
        
        commission = rate * quantity
        notional = quantity * price
        effective_pct = (commission / notional * Decimal("100")) if notional > 0 else Decimal("0")
        
        breakdown = {
            "model": "maker_taker",
            "liquidity": liquidity_type,
            "maker_rate": float(self.maker_rate),
            "taker_rate": float(self.taker_rate),
            "applied_rate": float(rate)
        }
        
        return CommissionResult(
            commission=commission,
            per_unit=rate,
            effective_pct=effective_pct,
            breakdown=breakdown
        )


class FutureStyleCommission(CommissionModel):
    """
    Futures-style commission.
    
    Typical for Brazilian futures (WDO, WIN):
    - Per-contract fee
    - Exchange fee (B3)
    - Clearing fee
    - May have day-trade vs position differential
    
    Example (WDO):
    - Brokerage: R$ 1.20 per contract (day-trade)
    - Exchange fee: R$ 0.15 per contract
    - Total: R$ 1.35 per contract
    """
    
    def __init__(
        self,
        brokerage_per_contract: Decimal = Decimal("1.20"),
        exchange_fee_per_contract: Decimal = Decimal("0.15"),
        clearing_fee_per_contract: Decimal = Decimal("0"),
        day_trade_multiplier: Decimal = Decimal("0.5"),
        is_day_trade: bool = True
    ):
        """
        Initialize futures-style commission model.
        
        Args:
            brokerage_per_contract: Broker commission per contract
            exchange_fee_per_contract: Exchange (B3) fee
            clearing_fee_per_contract: Clearing house fee
            day_trade_multiplier: Multiplier for day-trades (0.5 = 50% discount)
            is_day_trade: Whether this is a day-trade
        """
        self.brokerage = brokerage_per_contract
        self.exchange_fee = exchange_fee_per_contract
        self.clearing_fee = clearing_fee_per_contract
        self.day_trade_multiplier = day_trade_multiplier
        self.is_day_trade = is_day_trade
    
    def calculate_commission(
        self,
        quantity: Decimal,
        price: Decimal,
        side: str,
        **kwargs
    ) -> CommissionResult:
        """Calculate futures-style commission"""
        # Apply day-trade discount if applicable
        multiplier = self.day_trade_multiplier if self.is_day_trade else Decimal("1")
        
        # Calculate components
        brokerage = self.brokerage * quantity * multiplier
        exchange = self.exchange_fee * quantity
        clearing = self.clearing_fee * quantity
        
        commission = brokerage + exchange + clearing
        
        notional = quantity * price
        effective_pct = (commission / notional * Decimal("100")) if notional > 0 else Decimal("0")
        
        breakdown = {
            "model": "future_style",
            "is_day_trade": self.is_day_trade,
            "brokerage": float(brokerage),
            "exchange_fee": float(exchange),
            "clearing_fee": float(clearing),
            "total": float(commission),
            "multiplier": float(multiplier)
        }
        
        return CommissionResult(
            commission=commission,
            per_unit=commission / quantity if quantity > 0 else Decimal("0"),
            effective_pct=effective_pct,
            breakdown=breakdown
        )


def create_commission_model(
    model_type: CommissionModelType,
    **kwargs
) -> CommissionModel:
    """
    Factory function to create commission models.
    
    Args:
        model_type: Type of commission model
        **kwargs: Model-specific parameters
    
    Returns:
        CommissionModel instance
    
    Example:
        model = create_commission_model(CommissionModelType.PERCENTAGE, percentage=Decimal("0.001"))
    """
    if model_type == CommissionModelType.NONE:
        return NoCommission()
    elif model_type == CommissionModelType.FIXED:
        return FixedCommission(kwargs.get("per_trade", Decimal("5.00")))
    elif model_type == CommissionModelType.PER_SHARE:
        return PerShareCommission(kwargs.get("per_unit", Decimal("0.05")))
    elif model_type == CommissionModelType.PERCENTAGE:
        return PercentageCommission(kwargs.get("percentage", Decimal("0.001")))
    elif model_type == CommissionModelType.TIERED:
        return TieredCommission(kwargs.get("tiers", []))
    elif model_type == CommissionModelType.MAKER_TAKER:
        return MakerTakerCommission(
            kwargs.get("maker_rate", Decimal("-0.02")),
            kwargs.get("taker_rate", Decimal("0.05"))
        )
    elif model_type == CommissionModelType.FUTURE_STYLE:
        return FutureStyleCommission(
            kwargs.get("brokerage_per_contract", Decimal("1.20")),
            kwargs.get("exchange_fee_per_contract", Decimal("0.15")),
            kwargs.get("clearing_fee_per_contract", Decimal("0")),
            kwargs.get("day_trade_multiplier", Decimal("0.5")),
            kwargs.get("is_day_trade", True)
        )
    else:
        raise ValueError(f"Unknown commission model type: {model_type}")