"""
Tests for Strategy Context

Tests for DataConfig, RiskConfig, ExecutionConfig, and StrategyContext.
"""
import pytest
from decimal import Decimal
from datetime import datetime

from engine.strategy.context import (
    StrategyContext,
    DataConfig,
    RiskConfig,
    ExecutionConfig
)
from engine.strategy.exceptions import InitializationError


class TestDataConfig:
    """Test DataConfig"""
    
    def test_default_values(self):
        """Default DataConfig values"""
        config = DataConfig(symbols=["WDO"])
        assert config.symbols == ["WDO"]
        assert config.timeframe == "5m"
        assert config.warmup_bars == 100
        assert config.realtime is False
    
    def test_custom_values(self):
        """Custom DataConfig values"""
        config = DataConfig(
            symbols=["WDO", "WIN"],
            timeframe="1h",
            warmup_bars=200,
            realtime=True
        )
        assert config.symbols == ["WDO", "WIN"]
        assert config.timeframe == "1h"
        assert config.warmup_bars == 200
        assert config.realtime is True
    
    def test_empty_symbols_raises_error(self):
        """Empty symbols list raises error"""
        with pytest.raises(InitializationError):
            DataConfig(symbols=[])
    
    def test_invalid_timeframe_raises_error(self):
        """Invalid timeframe raises error"""
        with pytest.raises(InitializationError):
            DataConfig(symbols=["WDO"], timeframe="invalid")
    
    def test_negative_warmup_raises_error(self):
        """Negative warmup_bars raises error"""
        with pytest.raises(InitializationError):
            DataConfig(symbols=["WDO"], warmup_bars=-1)
    
    def test_valid_timeframes(self):
        """All valid timeframes"""
        valid = ["1m", "5m", "15m", "30m", "1h", "4h", "1D", "1W", "1M"]
        for tf in valid:
            config = DataConfig(symbols=["WDO"], timeframe=tf)
            assert config.timeframe == tf


class TestRiskConfig:
    """Test RiskConfig"""
    
    def test_default_values(self):
        """Default RiskConfig values"""
        config = RiskConfig()
        assert config.max_position_size == Decimal("10")
        assert config.max_position_value == Decimal("50000")
        assert config.max_daily_loss == Decimal("1000")
        assert config.max_drawdown == Decimal("0.05")
        assert config.max_exposure == Decimal("0.50")
        assert config.require_stop_loss is False
    
    def test_custom_values(self):
        """Custom RiskConfig values"""
        config = RiskConfig(
            max_position_size=Decimal("20"),
            max_daily_loss=Decimal("2000"),
            max_drawdown=Decimal("0.10"),
            require_stop_loss=True
        )
        assert config.max_position_size == Decimal("20")
        assert config.max_daily_loss == Decimal("2000")
        assert config.max_drawdown == Decimal("0.10")
        assert config.require_stop_loss is True
    
    def test_zero_position_size_raises_error(self):
        """Zero max_position_size raises error"""
        with pytest.raises(InitializationError):
            RiskConfig(max_position_size=Decimal("0"))
    
    def test_negative_position_size_raises_error(self):
        """Negative max_position_size raises error"""
        with pytest.raises(InitializationError):
            RiskConfig(max_position_size=Decimal("-5"))
    
    def test_zero_daily_loss_raises_error(self):
        """Zero max_daily_loss raises error"""
        with pytest.raises(InitializationError):
            RiskConfig(max_daily_loss=Decimal("0"))
    
    def test_invalid_drawdown_raises_error(self):
        """Invalid max_drawdown raises error"""
        with pytest.raises(InitializationError):
            RiskConfig(max_drawdown=Decimal("1.5"))  # > 1
        
        with pytest.raises(InitializationError):
            RiskConfig(max_drawdown=Decimal("0"))  # <= 0
    
    def test_invalid_exposure_raises_error(self):
        """Invalid max_exposure raises error"""
        with pytest.raises(InitializationError):
            RiskConfig(max_exposure=Decimal("1.5"))
        
        with pytest.raises(InitializationError):
            RiskConfig(max_exposure=Decimal("0"))


class TestExecutionConfig:
    """Test ExecutionConfig"""
    
    def test_default_values(self):
        """Default ExecutionConfig values"""
        config = ExecutionConfig()
        assert config.slippage_model == "percentage"
        assert config.commission_model == "per_share"
        assert config.default_order_type == "MARKET"
        assert config.simulate_partial_fills is True
    
    def test_custom_values(self):
        """Custom ExecutionConfig values"""
        config = ExecutionConfig(
            slippage_model="fixed",
            commission_model="percentage",
            default_order_type="LIMIT",
            require_stop_loss=True
        )
        assert config.slippage_model == "fixed"
        assert config.commission_model == "percentage"
        assert config.default_order_type == "LIMIT"
    
    def test_invalid_slippage_model_raises_error(self):
        """Invalid slippage_model raises error"""
        with pytest.raises(InitializationError):
            ExecutionConfig(slippage_model="invalid")
    
    def test_invalid_commission_model_raises_error(self):
        """Invalid commission_model raises error"""
        with pytest.raises(InitializationError):
            ExecutionConfig(commission_model="invalid")
    
    def test_valid_models(self):
        """All valid models"""
        valid_models = ["none", "fixed", "percentage", "per_share", "tiered", "maker_taker"]
        
        for model in valid_models:
            config = ExecutionConfig(slippage_model=model)
            assert config.slippage_model == model
            
            config = ExecutionConfig(commission_model=model)
            assert config.commission_model == model


class TestStrategyContext:
    """Test StrategyContext"""
    
    def test_create_with_defaults(self):
        """Create context with defaults"""
        context = StrategyContext.create(symbols=["WDO"])
        
        assert context.data.symbols == ["WDO"]
        assert context.data.timeframe == "5m"
        assert context.initial_capital == Decimal("100000")
        assert context.risk.max_position_size == Decimal("10")
        assert context.risk.max_daily_loss == Decimal("1000")
    
    def test_create_with_custom_values(self):
        """Create context with custom values"""
        context = StrategyContext.create(
            symbols=["WDO", "WIN"],
            initial_capital=Decimal("200000"),
            timeframe="1h",
            max_position_size=Decimal("20"),
            max_daily_loss=Decimal("2000"),
            max_drawdown=Decimal("0.10")
        )
        
        assert context.data.symbols == ["WDO", "WIN"]
        assert context.data.timeframe == "1h"
        assert context.initial_capital == Decimal("200000")
        assert context.risk.max_position_size == Decimal("20")
        assert context.risk.max_daily_loss == Decimal("2000")
        assert context.risk.max_drawdown == Decimal("0.10")
    
    def test_create_with_parameters(self):
        """Create context with custom parameters"""
        context = StrategyContext.create(
            symbols=["WDO"],
            risk_per_trade=Decimal("0.02"),
            max_trades_per_day=10,
            strategy_type="momentum"
        )
        
        assert context.get_param('risk_per_trade') == Decimal("0.02")
        assert context.get_param('max_trades_per_day') == 10
        assert context.get_param('strategy_type') == "momentum"
    
    def test_set_execution_engine(self):
        """Set execution engine"""
        context = StrategyContext.create(symbols=["WDO"])
        engine = object()
        
        context.set_execution_engine(engine)
        assert context.execution_engine == engine
    
    def test_set_portfolio(self):
        """Set portfolio"""
        context = StrategyContext.create(symbols=["WDO"])
        portfolio = object()
        
        context.set_portfolio(portfolio)
        assert context.portfolio == portfolio
    
    def test_set_risk_engine(self):
        """Set risk engine"""
        context = StrategyContext.create(symbols=["WDO"])
        risk_engine = object()
        
        context.set_risk_engine(risk_engine)
        assert context.risk_engine == risk_engine
    
    def test_set_logger(self):
        """Set logger"""
        context = StrategyContext.create(symbols=["WDO"])
        logger = object()
        
        context.set_logger(logger)
        assert context.logger == logger
    
    def test_get_param_with_default(self):
        """Get parameter with default"""
        context = StrategyContext.create(symbols=["WDO"])
        
        value = context.get_param('missing', 'default')
        assert value == 'default'
    
    def test_set_get_param(self):
        """Set and get parameter"""
        context = StrategyContext.create(symbols=["WDO"])
        
        context.set_param('test', 'value')
        assert context.get_param('test') == 'value'
    
    def test_get_set_metadata(self):
        """Get and set metadata"""
        context = StrategyContext.create(symbols=["WDO"])
        
        context.set_metadata('version', '1.0.0')
        assert context.get_metadata('version') == '1.0.0'
    
    def test_start_stop(self):
        """Start and stop context"""
        context = StrategyContext.create(symbols=["WDO"])
        
        assert context.started_at is None
        context.start()
        assert context.started_at is not None
        
        assert context.stopped_at is None
        context.stop()
        assert context.stopped_at is not None
    
    def test_update_capital(self):
        """Update current capital"""
        context = StrategyContext.create(
            symbols=["WDO"],
            initial_capital=Decimal("100000")
        )
        
        assert context.current_capital == Decimal("100000")
        context.update_capital(Decimal("105000"))
        assert context.current_capital == Decimal("105000")
    
    def test_get_total_pnl(self):
        """Get total P&L"""
        context = StrategyContext.create(
            symbols=["WDO"],
            initial_capital=Decimal("100000")
        )
        
        assert context.get_total_pnl() == Decimal("0")
        
        context.update_capital(Decimal("105000"))
        assert context.get_total_pnl() == Decimal("5000")
        
        context.update_capital(Decimal("95000"))
        assert context.get_total_pnl() == Decimal("-5000")
    
    def test_get_total_pnl_percent(self):
        """Get total P&L percentage"""
        context = StrategyContext.create(
            symbols=["WDO"],
            initial_capital=Decimal("100000")
        )
        
        context.update_capital(Decimal("105000"))
        assert context.get_total_pnl_percent() == Decimal("5")
        
        context.update_capital(Decimal("95000"))
        assert context.get_total_pnl_percent() == Decimal("-5")
    
    def test_to_dict(self):
        """Convert to dictionary"""
        context = StrategyContext.create(
            symbols=["WDO"],
            initial_capital=Decimal("100000")
        )
        context.start()
        
        result = context.to_dict()
        
        assert 'data' in result
        assert 'risk' in result
        assert 'execution' in result
        assert result['initial_capital'] == "100000"
        assert result['current_capital'] == "100000"
        assert result['started_at'] is not None
    
    def test_create_with_all_risk_params(self):
        """Create with all risk parameters"""
        context = StrategyContext.create(
            symbols=["WDO"],
            max_position_size=Decimal("15"),
            max_position_value=Decimal("75000"),
            max_daily_loss=Decimal("1500"),
            max_drawdown=Decimal("0.07"),
            max_exposure=Decimal("0.60"),
            require_stop_loss=True,
            require_take_profit=True
        )
        
        assert context.risk.max_position_size == Decimal("15")
        assert context.risk.max_position_value == Decimal("75000")
        assert context.risk.max_daily_loss == Decimal("1500")
        assert context.risk.max_drawdown == Decimal("0.07")
        assert context.risk.max_exposure == Decimal("0.60")
        assert context.risk.require_stop_loss is True
        assert context.risk.require_take_profit is True
    
    def test_create_with_execution_params(self):
        """Create with execution parameters"""
        context = StrategyContext.create(
            symbols=["WDO"],
            slippage_model="fixed",
            slippage_rate=Decimal("0.01"),
            commission_model="percentage",
            commission_per_unit=Decimal("0.001")
        )
        
        assert context.execution.slippage_model == "fixed"
        assert context.execution.commission_model == "percentage"


__all__ = [
    'TestDataConfig',
    'TestRiskConfig',
    'TestExecutionConfig',
    'TestStrategyContext'
]