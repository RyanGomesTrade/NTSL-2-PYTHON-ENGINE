"""
Slippage Models

Implements various slippage models for realistic order execution simulation.
Slippage is the difference between expected and actual fill prices.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from decimal import Decimal
from typing import Optional
from enum import Enum
import random


class SlippageModelType(Enum):
    """Available slippage model types"""
    NONE = "none"
    FIXED = "fixed"
    PERCENTAGE = "percentage"
    VOLUME_BASED = "volume_based"
    VOLATILITY_BASED = "volatility_based"
    RANDOM = "random"


@dataclass
class SlippageResult:
    """
    Result of slippage calculation.
    
    Attributes:
        original_price: Expected price before slippage
        slipped_price: Actual price after slippage
        slippage_amount: Absolute slippage (price difference)
        slippage_pct: Slippage as percentage
        direction: Price movement direction (positive = adverse)
    """
    original_price: Decimal
    slipped_price: Decimal
    slippage_amount: Decimal
    slippage_pct: Decimal
    direction: int  # 1 = adverse, -1 = favorable, 0 = none
    
    @property
    def is_adverse(self) -> bool:
        """Check if slippage was adverse (cost money)"""
        return self.direction > 0
    
    @property
    def is_favorable(self) -> bool:
        """Check if slippage was favorable (saved money)"""
        return self.direction < 0


class SlippageModel(ABC):
    """Abstract base class for slippage models"""
    
    @abstractmethod
    def calculate_slippage(
        self,
        price: Decimal,
        quantity: Decimal,
        side: str,
        candle_high: Optional[Decimal] = None,
        candle_low: Optional[Decimal] = None,
        candle_volume: Optional[Decimal] = None,
        **kwargs
    ) -> SlippageResult:
        """
        Calculate slippage for an order.
        
        Args:
            price: Expected execution price
            quantity: Order quantity
            side: "buy" or "sell"
            candle_high: Candle high (for range checks)
            candle_low: Candle low (for range checks)
            candle_volume: Candle volume (for volume-based models)
            **kwargs: Additional model-specific parameters
        
        Returns:
            SlippageResult with original and slipped prices
        """
        pass


class NoSlippage(SlippageModel):
    """
    No slippage model.
    
    Orders execute exactly at the expected price.
    Useful for testing and baseline comparisons.
    """
    
    def calculate_slippage(
        self,
        price: Decimal,
        quantity: Decimal,
        side: str,
        **kwargs
    ) -> SlippageResult:
        return SlippageResult(
            original_price=price,
            slipped_price=price,
            slippage_amount=Decimal("0"),
            slippage_pct=Decimal("0"),
            direction=0,
        )


class FixedSlippage(SlippageModel):
    """
    Fixed slippage model.
    
    Adds a fixed number of ticks to the execution price.
    
    Example: 1 tick slippage on WDO (R$ 50/tick) = R$ 50 per contract
    """
    
    def __init__(self, ticks: Decimal = Decimal("1")):
        """
        Initialize fixed slippage model.
        
        Args:
            ticks: Number of ticks of slippage (always adverse)
        """
        if ticks < 0:
            raise ValueError("Ticks must be non-negative")
        self.ticks = ticks
    
    def calculate_slippage(
        self,
        price: Decimal,
        quantity: Decimal,
        side: str,
        tick_size: Decimal = Decimal("0.05"),
        **kwargs
    ) -> SlippageResult:
        """
        Calculate fixed slippage.
        
        Args:
            price: Expected price
            side: "buy" or "sell"
            tick_size: Minimum price increment
        """
        if tick_size <= 0:
            raise ValueError("Tick size must be positive")
        
        slippage_amount = self.ticks * tick_size
        
        # For buys, slippage increases price
        # For sells, slippage decreases price
        if side == "buy":
            slipped_price = price + slippage_amount
        else:
            slipped_price = price - slippage_amount
        
        slippage_pct = (slippage_amount / price * Decimal("100")) if price > 0 else Decimal("0")
        
        return SlippageResult(
            original_price=price,
            slipped_price=slipped_price,
            slippage_amount=slippage_amount,
            slippage_pct=slippage_pct,
            direction=1,  # Always adverse
        )


class PercentageSlippage(SlippageModel):
    """
    Percentage slippage model.
    
    Adds a percentage of the price as slippage.
    
    Example: 0.1% slippage on R$ 100,000 = R$ 100
    """
    
    def __init__(self, percentage: Decimal = Decimal("0.001")):
        """
        Initialize percentage slippage model.
        
        Args:
            percentage: Slippage as decimal (0.001 = 0.1%)
        """
        if percentage < 0:
            raise ValueError("Percentage must be non-negative")
        self.percentage = percentage
    
    def calculate_slippage(
        self,
        price: Decimal,
        quantity: Decimal,
        side: str,
        **kwargs
    ) -> SlippageResult:
        """Calculate percentage slippage"""
        slippage_amount = price * self.percentage
        
        if side == "buy":
            slipped_price = price + slippage_amount
        else:
            slipped_price = price - slippage_amount
        
        slippage_pct = self.percentage * Decimal("100")
        
        return SlippageResult(
            original_price=price,
            slipped_price=slipped_price,
            slippage_amount=slippage_amount,
            slippage_pct=slippage_pct,
            direction=1,  # Always adverse
        )


class VolumeBasedSlippage(SlippageModel):
    """
    Volume-based slippage model.
    
    Slippage increases with order size relative to market volume.
    Larger orders have more market impact.
    
    Formula: slippage_pct = base_pct + (order_volume / market_volume) * impact_factor
    """
    
    def __init__(
        self,
        base_pct: Decimal = Decimal("0.0005"),
        impact_factor: Decimal = Decimal("0.01")
    ):
        """
        Initialize volume-based slippage model.
        
        Args:
            base_pct: Base slippage percentage (e.g., 0.05%)
            impact_factor: Multiplier for volume impact
        """
        self.base_pct = base_pct
        self.impact_factor = impact_factor
    
    def calculate_slippage(
        self,
        price: Decimal,
        quantity: Decimal,
        side: str,
        candle_volume: Optional[Decimal] = None,
        **kwargs
    ) -> SlippageResult:
        """
        Calculate volume-based slippage.
        
        Args:
            candle_volume: Total candle volume (required)
        """
        if candle_volume is None or candle_volume <= 0:
            raise ValueError("candle_volume must be provided and positive")
        
        # Calculate volume impact
        volume_ratio = quantity / candle_volume
        slippage_pct = self.base_pct + (volume_ratio * self.impact_factor)
        
        # Cap slippage at reasonable levels (e.g., 5%)
        slippage_pct = min(slippage_pct, Decimal("0.05"))
        
        slippage_amount = price * slippage_pct
        
        if side == "buy":
            slipped_price = price + slippage_amount
        else:
            slipped_price = price - slippage_amount
        
        return SlippageResult(
            original_price=price,
            slipped_price=slipped_price,
            slippage_amount=slippage_amount,
            slippage_pct=slippage_pct * Decimal("100"),
            direction=1,
        )


class VolatilityBasedSlippage(SlippageModel):
    """
    Volatility-based slippage model.
    
    Slippage increases with market volatility.
    Uses candle range (high-low) as volatility proxy.
    
    Formula: slippage_pct = base_pct + (candle_range / price) * volatility_factor
    """
    
    def __init__(
        self,
        base_pct: Decimal = Decimal("0.0005"),
        volatility_factor: Decimal = Decimal("0.1")
    ):
        """
        Initialize volatility-based slippage model.
        
        Args:
            base_pct: Base slippage percentage
            volatility_factor: Multiplier for volatility impact
        """
        self.base_pct = base_pct
        self.volatility_factor = volatility_factor
    
    def calculate_slippage(
        self,
        price: Decimal,
        quantity: Decimal,
        side: str,
        candle_high: Optional[Decimal] = None,
        candle_low: Optional[Decimal] = None,
        **kwargs
    ) -> SlippageResult:
        """
        Calculate volatility-based slippage.
        
        Args:
            candle_high: Candle high price (required)
            candle_low: Candle low price (required)
        """
        if candle_high is None or candle_low is None:
            raise ValueError("candle_high and candle_low must be provided")
        
        if candle_high <= candle_low:
            raise ValueError("candle_high must be greater than candle_low")
        
        # Calculate volatility (candle range as % of price)
        candle_range = candle_high - candle_low
        volatility = candle_range / price if price > 0 else Decimal("0")
        
        # Calculate slippage
        slippage_pct = self.base_pct + (volatility * self.volatility_factor)
        
        # Cap at reasonable levels
        slippage_pct = min(slippage_pct, Decimal("0.05"))
        
        slippage_amount = price * slippage_pct
        
        if side == "buy":
            slipped_price = price + slippage_amount
        else:
            slipped_price = price - slippage_amount
        
        return SlippageResult(
            original_price=price,
            slipped_price=slipped_price,
            slippage_amount=slippage_amount,
            slippage_pct=slippage_pct * Decimal("100"),
            direction=1,
        )


class RandomSlippage(SlippageModel):
    """
    Random slippage model.
    
    Adds random slippage within a specified range.
    Can simulate both adverse and favorable slippage.
    
    Useful for Monte Carlo analysis and stress testing.
    """
    
    def __init__(
        self,
        min_pct: Decimal = Decimal("-0.001"),
        max_pct: Decimal = Decimal("0.002"),
        seed: Optional[int] = None
    ):
        """
        Initialize random slippage model.
        
        Args:
            min_pct: Minimum slippage (can be negative for favorable)
            max_pct: Maximum slippage (should be positive)
            seed: Random seed for reproducibility
        """
        if min_pct > max_pct:
            raise ValueError("min_pct must be <= max_pct")
        
        self.min_pct = min_pct
        self.max_pct = max_pct
        
        if seed is not None:
            random.seed(seed)
    
    def calculate_slippage(
        self,
        price: Decimal,
        quantity: Decimal,
        side: str,
        **kwargs
    ) -> SlippageResult:
        """Calculate random slippage"""
        # Generate random slippage percentage
        slippage_pct = Decimal(str(random.uniform(float(self.min_pct), float(self.max_pct))))
        
        slippage_amount = price * abs(slippage_pct)
        
        # Determine direction based on slippage sign
        if slippage_pct > 0:
            # Adverse slippage
            if side == "buy":
                slipped_price = price + slippage_amount
            else:
                slipped_price = price - slippage_amount
            direction = 1
        elif slippage_pct < 0:
            # Favorable slippage
            if side == "buy":
                slipped_price = price - slippage_amount
            else:
                slipped_price = price + slippage_amount
            direction = -1
        else:
            slipped_price = price
            direction = 0
        
        return SlippageResult(
            original_price=price,
            slipped_price=slipped_price,
            slippage_amount=abs(slippage_amount),
            slippage_pct=abs(slippage_pct) * Decimal("100"),
            direction=direction,
        )


def create_slippage_model(
    model_type: SlippageModelType,
    **kwargs
) -> SlippageModel:
    """
    Factory function to create slippage models.
    
    Args:
        model_type: Type of slippage model
        **kwargs: Model-specific parameters
    
    Returns:
        SlippageModel instance
    
    Example:
        model = create_slippage_model(SlippageModelType.PERCENTAGE, percentage=Decimal("0.001"))
    """
    if model_type == SlippageModelType.NONE:
        return NoSlippage()
    elif model_type == SlippageModelType.FIXED:
        return FixedSlippage(kwargs.get("ticks", Decimal("1")))
    elif model_type == SlippageModelType.PERCENTAGE:
        return PercentageSlippage(kwargs.get("percentage", Decimal("0.001")))
    elif model_type == SlippageModelType.VOLUME_BASED:
        return VolumeBasedSlippage(
            kwargs.get("base_pct", Decimal("0.0005")),
            kwargs.get("impact_factor", Decimal("0.01"))
        )
    elif model_type == SlippageModelType.VOLATILITY_BASED:
        return VolatilityBasedSlippage(
            kwargs.get("base_pct", Decimal("0.0005")),
            kwargs.get("volatility_factor", Decimal("0.1"))
        )
    elif model_type == SlippageModelType.RANDOM:
        return RandomSlippage(
            kwargs.get("min_pct", Decimal("-0.001")),
            kwargs.get("max_pct", Decimal("0.002")),
            kwargs.get("seed")
        )
    else:
        raise ValueError(f"Unknown slippage model type: {model_type}")