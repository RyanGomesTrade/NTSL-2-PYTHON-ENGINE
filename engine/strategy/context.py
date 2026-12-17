"""
Strategy Context - Complete Dependency Injection

The StrategyContext provides the strategy with access to:
- Configuration (data, risk, execution)
- Execution Engine (order submission)
- Portfolio (position tracking)
- Risk Engine (pre-trade validation)
- Data Feed (market data)
- Statistics (performance metrics)
- Logger (logging)

All dependencies are injected at initialization.
"""
from dataclasses import dataclass, field
from datetime import datetime, time
from decimal import Decimal
from typing import Optional, Dict, Any, List, Type, TYPE_CHECKING
from pathlib import Path

from .exceptions import InitializationError
from ..risk import RiskEngine, RiskEngineConfig, RiskLimits

if TYPE_CHECKING:
    from ..execution import Portfolio, ExecutionEngine
    from ..risk import RiskEngine
    from .indicators import IndicatorRegistry


@dataclass
class DataConfig:
    """
    Data feed configuration.
    
    Attributes:
        symbols: List of symbols to trade (e.g., ["WDO", "WIN"])
        timeframe: Bar timeframe (e.g., "1m", "5m", "1h", "1D")
        start_time: Backtest start time
        end_time: Backtest end time
        warmup_bars: Number of bars for indicator warmup
        realtime: Enable real-time data (live trading)
    """
    symbols: List[str] = field(default_factory=list)
    timeframe: str = "5m"
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    warmup_bars: int = 100
    realtime: bool = False
   
    def __post_init__(self):
        if not self.symbols:
            raise InitializationError("DataConfig: symbols list cannot be empty")
        if self.timeframe not in ["1m", "5m", "15m", "30m", "1h", "4h", "1D", "1W", "1M"]:
            raise InitializationError(f"DataConfig: invalid timeframe {self.timeframe}")
        if self.warmup_bars < 0:
            raise InitializationError("DataConfig: warmup_bars must be >= 0")


@dataclass
class RiskConfig:
    """
    Risk management configuration.
    
    Attributes:
        max_position_size: Maximum position size per symbol (contracts)
        max_position_value: Maximum position value per symbol (currency)
        max_daily_loss: Maximum daily loss allowed (currency)
        max_drawdown: Maximum drawdown allowed (percentage as decimal, e.g., 0.05 = 5%)
        max_exposure: Maximum total exposure (percentage of capital)
        max_orders_per_bar: Maximum orders per bar
        require_stop_loss: Require stop loss on all orders
        require_take_profit: Require take profit on all orders
    """
    max_position_size: Decimal = Decimal("10")
    max_position_value: Decimal = Decimal("50000")
    max_daily_loss: Decimal = Decimal("1000")
    max_drawdown: Decimal = Decimal("0.05")  # 5%
    max_exposure: Decimal = Decimal("0.50")  # 50%
    max_orders_per_bar: int = 5
    require_stop_loss: bool = False
    require_take_profit: bool = False
   
    def __post_init__(self):
        if self.max_position_size <= Decimal("0"):
            raise InitializationError("RiskConfig: max_position_size must be > 0")
        if self.max_daily_loss <= Decimal("0"):
            raise InitializationError("RiskConfig: max_daily_loss must be > 0")
        if not Decimal("0") < self.max_drawdown <= Decimal("1"):
            raise InitializationError("RiskConfig: max_drawdown must be between 0 and 1")
        if not Decimal("0") < self.max_exposure <= Decimal("1"):
            raise InitializationError("RiskConfig: max_exposure must be between 0 and 1")


@dataclass
class ExecutionConfig:
    """
    Execution configuration.
    
    Attributes:
        slippage_model: Slippage model name ("none", "fixed", "percentage")
        slippage_params: Slippage model parameters
        commission_model: Commission model name ("none", "fixed", "percentage", "per_share")
        commission_params: Commission model parameters
        default_order_type: Default order type ("MARKET", "LIMIT")
        default_time_in_force: Default time in force ("DAY", "GTC", "IOC")
        simulate_partial_fills: Enable partial fill simulation
        fill_on_next_bar: Fill orders on next bar (vs immediate)
        require_stop_loss: Require stop loss on all orders
        require_take_profit: Require take profit on all orders
    """
    slippage_model: str = "percentage"
    slippage_params: Dict[str, Any] = field(default_factory=lambda: {"rate": Decimal("0.0001")})
    commission_model: str = "per_share"
    commission_params: Dict[str, Any] = field(default_factory=lambda: {"per_unit": Decimal("0.05")})
    default_order_type: str = "MARKET"
    default_time_in_force: str = "DAY"
    simulate_partial_fills: bool = True
    fill_on_next_bar: bool = False
    require_stop_loss: bool = False
    require_take_profit: bool = False
   
    def __post_init__(self):
        valid_models = ["none", "fixed", "percentage", "per_share", "tiered", "maker_taker"]
        if self.slippage_model not in valid_models:
            raise InitializationError(f"ExecutionConfig: invalid slippage_model {self.slippage_model}")
        if self.commission_model not in valid_models:
            raise InitializationError(f"ExecutionConfig: invalid commission_model {self.commission_model}")


@dataclass
class StrategyContext:
    """
    Complete strategy context with dependency injection.
    
    Provides strategy with access to:
    - Configuration (data, risk, execution)
    - Execution Engine (order submission)
    - Portfolio (position and cash tracking)
    - Risk Engine (pre-trade validation)
    - Indicator Registry (indicator management)
    - Statistics (performance metrics)
    - Logger (logging)
    - Parameters (custom parameters)
    
    Example:
        # Create context
        context = StrategyContext.create(
            symbols=["WDO", "WIN"],
            initial_capital=Decimal("100000"),
            timeframe="5m",
            max_position_size=Decimal("10"),
            max_daily_loss=Decimal("500")
        )
        
        # Access configuration
        print(f"Trading: {context.data.symbols}")
        print(f"Timeframe: {context.data.timeframe}")
        print(f"Max Position: {context.risk.max_position_size}")
        
        # Submit order (via execution engine)
        if context.execution_engine:
            order = context.execution_engine.submit_order(signal)
        
        # Check position
        if context.portfolio:
            position = context.portfolio.get_position("WDO")
            print(f"Position: {position.quantity}")
    """
   
    # Configuration
    data: DataConfig = field(default_factory=DataConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
   
    # Dependencies (injected)
    execution_engine: Optional[Any] = None
    portfolio: Optional[Any] = None
    risk_engine: Optional["RiskEngine"] = None
    indicator_registry: Optional[Any] = None
   
    # State
    initial_capital: Decimal = Decimal("100000")
    current_capital: Decimal = Decimal("100000")
    parameters: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
   
    # Logging
    logger: Optional[Any] = None
   
    # Timestamps
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    stopped_at: Optional[datetime] = None
   
    @classmethod
    def create(
        cls,
        symbols: List[str],
        initial_capital: Decimal = Decimal("100000"),
        timeframe: str = "5m",
        warmup_bars: int = 100,
        max_position_size: Decimal = Decimal("10"),
        max_position_value: Optional[Decimal] = None,
        max_daily_loss: Decimal = Decimal("1000"),
        max_drawdown: Decimal = Decimal("0.05"),
        max_exposure: Decimal = Decimal("0.50"),
        slippage_model: str = "percentage",
        slippage_rate: Decimal = Decimal("0.0001"),
        commission_model: str = "per_share",
        commission_per_unit: Decimal = Decimal("0.05"),
        require_stop_loss: bool = False,
        require_take_profit: bool = False,
        **kwargs
    ) -> 'StrategyContext':
        """
        Create StrategyContext with sensible defaults.
        
        Args:
            symbols: List of symbols to trade
            initial_capital: Starting capital
            timeframe: Bar timeframe
            warmup_bars: Indicator warmup bars
            max_position_size: Max position per symbol
            max_position_value: Max position value (optional)
            max_daily_loss: Max daily loss
            max_drawdown: Max drawdown (% as decimal)
            max_exposure: Max exposure (% as decimal)
            slippage_model: Slippage model
            slippage_rate: Slippage rate
            commission_model: Commission model
            commission_per_unit: Commission per contract
            require_stop_loss: Require SL on orders
            require_take_profit: Require TP on orders
            **kwargs: Additional parameters
        
        Returns:
            Configured StrategyContext
        
        Example:
            context = StrategyContext.create(
                symbols=["WDO"],
                initial_capital=Decimal("100000"),
                timeframe="5m",
                max_position_size=Decimal("10"),
                max_daily_loss=Decimal("500")
            )
        """
        # Data config
        data = DataConfig(
            symbols=symbols,
            timeframe=timeframe,
            warmup_bars=warmup_bars
        )
       
        # Risk config
        risk_kwargs = {
            'max_position_size': max_position_size,
            'max_daily_loss': max_daily_loss,
            'max_drawdown': max_drawdown,
            'max_exposure': max_exposure,
            'require_stop_loss': require_stop_loss,
            'require_take_profit': require_take_profit
        }
        if max_position_value:
            risk_kwargs['max_position_value'] = max_position_value
       
        risk = RiskConfig(**risk_kwargs)
       
        # Execution config
        execution = ExecutionConfig(
            slippage_model=slippage_model,
            slippage_params={'rate': slippage_rate},
            commission_model=commission_model,
            commission_params={'per_unit': commission_per_unit}
        )
       
        return cls(
            data=data,
            risk=risk,
            execution=execution,
            initial_capital=initial_capital,
            current_capital=initial_capital,
            parameters=kwargs
        )
   
    def set_execution_engine(self, engine: Any):
        """Set execution engine"""
        self.execution_engine = engine
   
    def set_portfolio(self, portfolio: Any):
        """Set portfolio"""
        self.portfolio = portfolio
   
    def set_risk_engine(self, engine: Any):
        """Set risk engine"""
        self.risk_engine = engine
   
    def set_indicator_registry(self, registry: Any):
        """Set indicator registry"""
        self.indicator_registry = registry
   
    def set_logger(self, logger: Any):
        """Set logger"""
        self.logger = logger

    def build_risk_engine(self) -> "RiskEngine":
        """Build and configure a RiskEngine from the context's risk configuration.
        
        Returns:
            Configured RiskEngine instance
        """
        limits = RiskLimits(
            max_position_size=self.risk.max_position_size,
            max_total_contracts=Decimal("50"),
            max_exposure_pct=self.risk.max_exposure,
            max_drawdown_pct=self.risk.max_drawdown * Decimal("100"),  # Convert to percentage
            max_daily_loss_pct=Decimal("5"),  # Default, could be derived from max_daily_loss
            min_cash=Decimal("0"),
            max_open_positions=5,
            max_portfolio_heat_pct=Decimal("30"),
            max_volatility=Decimal("0.03"),
            min_volatility=Decimal("0"),
            circuit_breaker_dd_pct=Decimal("25"),
            correlations={},
        )
        config = RiskEngineConfig(limits=limits, enabled=True, fail_fast=True)
        return RiskEngine(config)

    def get_param(self, name: str, default: Any = None) -> Any:
        """Get custom parameter"""
        return self.parameters.get(name, default)
   
    def set_param(self, name: str, value: Any):
        """Set custom parameter"""
        self.parameters[name] = value
   
    def get_metadata(self, name: str, default: Any = None) -> Any:
        """Get metadata value"""
        return self.metadata.get(name, default)
   
    def set_metadata(self, name: str, value: Any):
        """Set metadata value"""
        self.metadata[name] = value
   
    def start(self):
        """Mark context as started"""
        self.started_at = datetime.now()
   
    def stop(self):
        """Mark context as stopped"""
        self.stopped_at = datetime.now()
   
    def update_capital(self, new_capital: Decimal):
        """Update current capital"""
        self.current_capital = new_capital
   
    def get_total_pnl(self) -> Decimal:
        """Get total P&L"""
        return self.current_capital - self.initial_capital
   
    def get_total_pnl_percent(self) -> Decimal:
        """Get total P&L as percentage"""
        if self.initial_capital == Decimal("0"):
            return Decimal("0")
        return (self.get_total_pnl() / self.initial_capital) * Decimal("100")
   
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'data': {
                'symbols': self.data.symbols,
                'timeframe': self.data.timeframe,
                'warmup_bars': self.data.warmup_bars,
            },
            'risk': {
                'max_position_size': str(self.risk.max_position_size),
                'max_position_value': str(self.risk.max_position_value),
                'max_daily_loss': str(self.risk.max_daily_loss),
                'max_drawdown': str(self.risk.max_drawdown),
                'max_exposure': str(self.risk.max_exposure),
            },
            'execution': {
                'slippage_model': self.execution.slippage_model,
                'commission_model': self.execution.commission_model,
            },
            'initial_capital': str(self.initial_capital),
            'current_capital': str(self.current_capital),
            'total_pnl': str(self.get_total_pnl()),
            'total_pnl_percent': str(self.get_total_pnl_percent()),
            'started_at': self.started_at.isoformat() if self.started_at else None,
            'stopped_at': self.stopped_at.isoformat() if self.stopped_at else None,
        }


__all__ = [
    'StrategyContext',
    'DataConfig',
    'RiskConfig',
    'ExecutionConfig'
]