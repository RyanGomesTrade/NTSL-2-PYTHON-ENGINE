"""
Statistics Engine Tests

Tests for Trade, TradeStats, SessionStats, and StatisticsEngine.
"""

import pytest
from decimal import Decimal
from datetime import datetime, timedelta, date

from engine.statistics.engine import (
    TradeType,
    Trade,
    TradeStats,
    SessionStats,
    StatisticsEngine
)


class TestTradeType:
    """Test TradeType enum"""
    
    def test_trade_type_values(self):
        """Test enum values"""
        assert TradeType.LONG.value == "long"
        assert TradeType.SHORT.value == "short"


class TestTrade:
    """Test Trade dataclass"""
    
    def test_create_trade(self):
        """Create basic trade"""
        trade = Trade(
            trade_id="T001",
            symbol="WDO",
            side=TradeType.LONG,
            entry_price=Decimal("118000"),
            exit_price=Decimal("118500"),
            quantity=Decimal("10"),
            entry_time=datetime(2024, 1, 15, 10, 0),
            exit_time=datetime(2024, 1, 15, 10, 30),
            gross_pnl=Decimal("5000"),
            commission=Decimal("50"),
            net_pnl=Decimal("4950")
        )
        
        assert trade.trade_id == "T001"
        assert trade.symbol == "WDO"
        assert trade.side == TradeType.LONG
        assert trade.entry_price == Decimal("118000")
        assert trade.exit_price == Decimal("118500")
        assert trade.quantity == Decimal("10")
        assert trade.gross_pnl == Decimal("5000")
        assert trade.commission == Decimal("50")
        assert trade.net_pnl == Decimal("4950")
    
    def test_pnl_percent(self):
        """Test P&L percentage calculation"""
        trade = Trade(
            trade_id="T001",
            symbol="WDO",
            side=TradeType.LONG,
            entry_price=Decimal("100000"),
            exit_price=Decimal("101000"),
            quantity=Decimal("10"),
            entry_time=datetime(2024, 1, 15, 10, 0),
            exit_time=datetime(2024, 1, 15, 10, 30),
            gross_pnl=Decimal("10000"),
            commission=Decimal("100"),
            net_pnl=Decimal("9900")
        )
        
        # Entry value = 100000 * 10 = 1,000,000
        # P&L % = 9900 / 1000000 * 100 = 0.99%
        assert trade.pnl_percent == Decimal("0.99")
    
    def test_duration(self):
        """Test trade duration"""
        entry = datetime(2024, 1, 15, 10, 0)
        exit = datetime(2024, 1, 15, 10, 30)
        
        trade = Trade(
            trade_id="T001",
            symbol="WDO",
            side=TradeType.LONG,
            entry_price=Decimal("118000"),
            exit_price=Decimal("118500"),
            quantity=Decimal("10"),
            entry_time=entry,
            exit_time=exit,
            gross_pnl=Decimal("5000"),
            commission=Decimal("50"),
            net_pnl=Decimal("4950")
        )
        
        assert trade.duration == timedelta(minutes=30)
    
    def test_is_winner(self):
        """Test winner detection"""
        winning_trade = Trade(
            trade_id="T001",
            symbol="WDO",
            side=TradeType.LONG,
            entry_price=Decimal("118000"),
            exit_price=Decimal("118500"),
            quantity=Decimal("10"),
            entry_time=datetime(2024, 1, 15, 10, 0),
            exit_time=datetime(2024, 1, 15, 10, 30),
            gross_pnl=Decimal("5000"),
            commission=Decimal("50"),
            net_pnl=Decimal("4950")
        )
        
        losing_trade = Trade(
            trade_id="T002",
            symbol="WDO",
            side=TradeType.SHORT,
            entry_price=Decimal("118000"),
            exit_price=Decimal("118500"),
            quantity=Decimal("10"),
            entry_time=datetime(2024, 1, 15, 11, 0),
            exit_time=datetime(2024, 1, 15, 11, 30),
            gross_pnl=Decimal("-5000"),
            commission=Decimal("50"),
            net_pnl=Decimal("-5050")
        )
        
        assert winning_trade.is_winner is True
        assert losing_trade.is_winner is False
    
    def test_to_dict(self):
        """Test dictionary conversion"""
        trade = Trade(
            trade_id="T001",
            symbol="WDO",
            side=TradeType.LONG,
            entry_price=Decimal("118000"),
            exit_price=Decimal("118500"),
            quantity=Decimal("10"),
            entry_time=datetime(2024, 1, 15, 10, 0),
            exit_time=datetime(2024, 1, 15, 10, 30),
            gross_pnl=Decimal("5000"),
            commission=Decimal("50"),
            net_pnl=Decimal("4950"),
            exit_reason="Target hit"
        )
        
        d = trade.to_dict()
        
        assert d['trade_id'] == "T001"
        assert d['symbol'] == "WDO"
        assert d['side'] == "long"
        assert d['is_winner'] is True
        assert 'pnl_percent' in d
        assert 'duration_seconds' in d


class TestTradeStats:
    """Test TradeStats calculation"""
    
    def test_calculate_empty(self):
        """Calculate stats with no trades"""
        stats = TradeStats().calculate([])
        
        assert stats.total_trades == 0
        assert stats.win_rate == Decimal("0")
        assert stats.total_net_pnl == Decimal("0")
    
    def test_calculate_with_trades(self):
        """Calculate stats with trades"""
        trades = [
            Trade(
                trade_id="T001",
                symbol="WDO",
                side=TradeType.LONG,
                entry_price=Decimal("118000"),
                exit_price=Decimal("118500"),
                quantity=Decimal("10"),
                entry_time=datetime(2024, 1, 15, 10, 0),
                exit_time=datetime(2024, 1, 15, 10, 30),
                gross_pnl=Decimal("5000"),
                commission=Decimal("50"),
                net_pnl=Decimal("4950")
            ),
            Trade(
                trade_id="T002",
                symbol="WDO",
                side=TradeType.SHORT,
                entry_price=Decimal("118500"),
                exit_price=Decimal("118000"),
                quantity=Decimal("10"),
                entry_time=datetime(2024, 1, 15, 11, 0),
                exit_time=datetime(2024, 1, 15, 11, 30),
                gross_pnl=Decimal("5000"),
                commission=Decimal("50"),
                net_pnl=Decimal("4950")
            )
        ]
        
        stats = TradeStats().calculate(trades)
        
        assert stats.total_trades == 2
        assert stats.winning_trades == 2
        assert stats.losing_trades == 0
        assert stats.win_rate == Decimal("100")
        assert stats.total_net_pnl == Decimal("9900")
        assert stats.profit_factor == Decimal("0")  # No losing trades
    
    def test_profit_factor(self):
        """Test profit factor calculation"""
        trades = [
            Trade(
                trade_id="T001",
                side=TradeType.LONG,
                symbol="WDO",
                entry_price=Decimal("100"),
                exit_price=Decimal("110"),
                quantity=Decimal("1"),
                entry_time=datetime.now(),
                exit_time=datetime.now(),
                gross_pnl=Decimal("100"),
                commission=Decimal("0"),
                net_pnl=Decimal("100")
            ),
            Trade(
                trade_id="T002",
                side=TradeType.LONG,
                symbol="WDO",
                entry_price=Decimal("100"),
                exit_price=Decimal("90"),
                quantity=Decimal("1"),
                entry_time=datetime.now(),
                exit_time=datetime.now(),
                gross_pnl=Decimal("-50"),
                commission=Decimal("0"),
                net_pnl=Decimal("-50")
            )
        ]
        
        stats = TradeStats().calculate(trades)
        
        # Profit factor = 100 / 50 = 2.0
        assert stats.profit_factor == Decimal("2")


class TestSessionStats:
    """Test SessionStats dataclass"""
    
    def test_create_session(self):
        """Create session stats"""
        session = SessionStats(
            period_start=datetime(2024, 1, 15, 0, 0),
            period_end=datetime(2024, 1, 15, 23, 59),
            period_type='day',
            trades=10,
            net_pnl=Decimal("1000")
        )
        
        assert session.period_type == 'day'
        assert session.trades == 10
        assert session.is_profitable is True
    
    def test_is_profitable(self):
        """Test profitability check"""
        profitable = SessionStats(
            period_start=datetime.now(),
            period_end=datetime.now(),
            period_type='day',
            net_pnl=Decimal("100")
        )
        
        unprofitable = SessionStats(
            period_start=datetime.now(),
            period_end=datetime.now(),
            period_type='day',
            net_pnl=Decimal("-100")
        )
        
        assert profitable.is_profitable is True
        assert unprofitable.is_profitable is False
    
    def test_to_dict(self):
        """Test dictionary conversion"""
        session = SessionStats(
            period_start=datetime(2024, 1, 15, 0, 0),
            period_end=datetime(2024, 1, 15, 23, 59),
            period_type='day',
            trades=5,
            net_pnl=Decimal("500")
        )
        
        d = session.to_dict()
        
        assert d['period_type'] == 'day'
        assert d['trades'] == 5
        assert d['is_profitable'] is True


class TestStatisticsEngine:
    """Test StatisticsEngine"""
    
    def test_record_trade(self):
        """Record a trade"""
        engine = StatisticsEngine()
        
        trade = engine.record_trade(
            symbol="WDO",
            side=TradeType.LONG,
            entry_price=Decimal("118000"),
            exit_price=Decimal("118500"),
            quantity=Decimal("10"),
            entry_time=datetime(2024, 1, 15, 10, 0),
            exit_time=datetime(2024, 1, 15, 10, 30),
            gross_pnl=Decimal("5000"),
            commission=Decimal("50"),
            exit_reason="Target hit"
        )
        
        assert trade.trade_id == "T000001"
        assert len(engine.trades) == 1
        assert engine.trades[0] == trade
    
    def test_trade_counter(self):
        """Test trade ID incrementing"""
        engine = StatisticsEngine()
        
        trade1 = engine.record_trade(
            symbol="WDO", side=TradeType.LONG,
            entry_price=Decimal("100"), exit_price=Decimal("110"),
            quantity=Decimal("1"),
            entry_time=datetime.now(), exit_time=datetime.now(),
            gross_pnl=Decimal("10"), commission=Decimal("0")
        )
        
        trade2 = engine.record_trade(
            symbol="WDO", side=TradeType.LONG,
            entry_price=Decimal("100"), exit_price=Decimal("110"),
            quantity=Decimal("1"),
            entry_time=datetime.now(), exit_time=datetime.now(),
            gross_pnl=Decimal("10"), commission=Decimal("0")
        )
        
        assert trade1.trade_id == "T000001"
        assert trade2.trade_id == "T000002"
    
    def test_get_trade_stats(self):
        """Get trade statistics"""
        engine = StatisticsEngine()
        
        engine.record_trade(
            symbol="WDO", side=TradeType.LONG,
            entry_price=Decimal("100"), exit_price=Decimal("110"),
            quantity=Decimal("1"),
            entry_time=datetime.now(), exit_time=datetime.now(),
            gross_pnl=Decimal("100"), commission=Decimal("0")
        )
        
        engine.record_trade(
            symbol="WDO", side=TradeType.LONG,
            entry_price=Decimal("100"), exit_price=Decimal("90"),
            quantity=Decimal("1"),
            entry_time=datetime.now(), exit_time=datetime.now(),
            gross_pnl=Decimal("-50"), commission=Decimal("0")
        )
        
        stats = engine.get_trade_stats()
        
        assert stats.total_trades == 2
        assert stats.winning_trades == 1
        assert stats.losing_trades == 1
        assert stats.win_rate == Decimal("50")
        assert stats.total_net_pnl == Decimal("50")
    
    def test_get_trades_filter(self):
        """Filter trades"""
        engine = StatisticsEngine()
        
        engine.record_trade(
            symbol="WDO", side=TradeType.LONG,
            entry_price=Decimal("100"), exit_price=Decimal("110"),
            quantity=Decimal("1"),
            entry_time=datetime.now(), exit_time=datetime.now(),
            gross_pnl=Decimal("100"), commission=Decimal("0")
        )
        
        engine.record_trade(
            symbol="WIN", side=TradeType.SHORT,
            entry_price=Decimal("100"), exit_price=Decimal("90"),
            quantity=Decimal("1"),
            entry_time=datetime.now(), exit_time=datetime.now(),
            gross_pnl=Decimal("100"), commission=Decimal("0")
        )
        
        # Filter by symbol
        wdo_trades = engine.get_trades(symbol="WDO")
        assert len(wdo_trades) == 1
        assert wdo_trades[0].symbol == "WDO"
        
        # Filter by side
        long_trades = engine.get_trades(side=TradeType.LONG)
        assert len(long_trades) == 1
        
        # Filter by winner
        winners = engine.get_trades(is_winner=True)
        assert len(winners) == 2
    
    def test_get_session_stats(self):
        """Get session statistics"""
        engine = StatisticsEngine()
        
        # Record trades on different days
        engine.record_trade(
            symbol="WDO", side=TradeType.LONG,
            entry_price=Decimal("100"), exit_price=Decimal("110"),
            quantity=Decimal("1"),
            entry_time=datetime(2024, 1, 15, 10, 0),
            exit_time=datetime(2024, 1, 15, 10, 30),
            gross_pnl=Decimal("100"), commission=Decimal("0")
        )
        
        engine.record_trade(
            symbol="WDO", side=TradeType.LONG,
            entry_price=Decimal("100"), exit_price=Decimal("110"),
            quantity=Decimal("1"),
            entry_time=datetime(2024, 1, 15, 11, 0),
            exit_time=datetime(2024, 1, 15, 11, 30),
            gross_pnl=Decimal("100"), commission=Decimal("0")
        )
        
        sessions = engine.get_session_stats('day')
        
        assert len(sessions) == 1
        assert sessions[0].trades == 2
        assert sessions[0].net_pnl == Decimal("200")
    
    def test_generate_markdown_report(self):
        """Generate Markdown report"""
        engine = StatisticsEngine()
        
        engine.record_trade(
            symbol="WDO", side=TradeType.LONG,
            entry_price=Decimal("100"), exit_price=Decimal("110"),
            quantity=Decimal("1"),
            entry_time=datetime.now(), exit_time=datetime.now(),
            gross_pnl=Decimal("100"), commission=Decimal("0")
        )
        
        report = engine.generate_report(format='markdown')
        
        assert '# Trading Performance Report' in report
        assert 'Total Trades' in report
        assert '1' in report  # Should show 1 trade
    
    def test_generate_json_report(self):
        """Generate JSON report"""
        import json
        
        engine = StatisticsEngine()
        
        engine.record_trade(
            symbol="WDO", side=TradeType.LONG,
            entry_price=Decimal("100"), exit_price=Decimal("110"),
            quantity=Decimal("1"),
            entry_time=datetime.now(), exit_time=datetime.now(),
            gross_pnl=Decimal("100"), commission=Decimal("0")
        )
        
        report = engine.generate_report(format='json')
        report_dict = json.loads(report)
        
        assert 'trade_stats' in report_dict
        assert 'trades' in report_dict
        assert 'generated_at' in report_dict
    
    def test_reset(self):
        """Reset statistics"""
        engine = StatisticsEngine()
        
        engine.record_trade(
            symbol="WDO", side=TradeType.LONG,
            entry_price=Decimal("100"), exit_price=Decimal("110"),
            quantity=Decimal("1"),
            entry_time=datetime.now(), exit_time=datetime.now(),
            gross_pnl=Decimal("100"), commission=Decimal("0")
        )
        
        engine.reset()
        
        assert len(engine.trades) == 0
        assert engine.trade_counter == 0
        assert engine.get_trade_stats().total_trades == 0


__all__ = [
    'TestTradeType',
    'TestTrade',
    'TestTradeStats',
    'TestSessionStats',
    'TestStatisticsEngine'
]