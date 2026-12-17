"""
Tests for Strategy Registry

Tests for StrategyMetadata, StrategyRegistry, strategy decorator.
"""
import pytest
import json
from datetime import datetime

from engine.strategy.registry import (
    StrategyMetadata,
    StrategyRegistry,
    strategy
)


# Test strategies
@StrategyRegistry.register
class TestStrategyA:
    """Test strategy A"""
    name = "Test Strategy A"
    version = "1.0.0"
    description = "Test strategy for unit tests"
    category = "Test"
    tags = ["test", "simple"]


@StrategyRegistry.register
class TestStrategyB:
    """Test strategy B"""
    name = "Test Strategy B"
    version = "2.0.0"
    description = "Another test strategy"
    category = "Test"
    tags = ["test", "advanced"]
    min_capital = 10000.0
    risk_level = "HIGH"


@strategy(name="Decorated Strategy", version="1.5.0", category="Decorated", tags=["decorator"])
class DecoratedTestStrategy:
    """Test strategy with decorator"""
    description = "Strategy registered with decorator"


class TestStrategyMetadata:
    """Test StrategyMetadata"""
    
    def test_metadata_creation(self):
        """Create strategy metadata"""
        meta = StrategyMetadata(
            name="Test Strategy",
            version="1.0.0",
            description="Test description",
            author="Test Author",
            category="Test",
            tags=["test", "simple"]
        )
        
        assert meta.name == "Test Strategy"
        assert meta.version == "1.0.0"
        assert len(meta.tags) == 2
    
    def test_to_dict(self):
        """Convert to dictionary"""
        meta = StrategyMetadata(
            name="Test",
            version="1.0.0",
            category="Test",
            tags=["a", "b"],
            risk_level="LOW"
        )
        
        d = meta.to_dict()
        
        assert d['name'] == "Test"
        assert d['version'] == "1.0.0"
        assert d['category'] == "Test"
        assert d['tags'] == ["a", "b"]
        assert d['risk_level'] == "LOW"
    
    def test_to_json(self):
        """Convert to JSON"""
        meta = StrategyMetadata(name="Test", version="1.0.0")
        
        json_str = meta.to_json()
        
        assert isinstance(json_str, str)
        assert "Test" in json_str
        
        # Validate JSON
        parsed = json.loads(json_str)
        assert parsed['name'] == "Test"


class TestStrategyRegistry:
    """Test StrategyRegistry"""
    
    @pytest.fixture(autouse=True)
    def reset_registry(self):
        """Reset registry before each test"""
        StrategyRegistry.reset()
        # Re-register test strategies
        StrategyRegistry.register(TestStrategyA)
        StrategyRegistry.register(TestStrategyB)
        StrategyRegistry.register(DecoratedTestStrategy)
        yield
    
    def test_singleton(self):
        """Registry is singleton"""
        reg1 = StrategyRegistry()
        reg2 = StrategyRegistry()
        
        assert reg1 is reg2
    
    def test_register(self):
        """Register strategy"""
        class NewStrategy:
            name = "New Strategy"
            version = "1.0.0"
        
        StrategyRegistry.register(NewStrategy)
        
        assert StrategyRegistry.exists("New Strategy")
        assert StrategyRegistry.count() == 4
    
    def test_register_decorator(self):
        """Register via decorator"""
        # DecoratedTestStrategy already registered via decorator
        assert StrategyRegistry.exists("Decorated Strategy")
    
    def test_load_strategy(self):
        """Load strategy by name"""
        strategy = StrategyRegistry.load("Test Strategy A")
        
        assert strategy is not None
        assert strategy.__class__.__name__ == "TestStrategyA"
    
    def test_load_by_alias(self):
        """Load strategy by alias"""
        # Class name should be alias
        strategy = StrategyRegistry.load("TestStrategyA")
        
        assert strategy is not None
    
    def test_load_with_params(self):
        """Load strategy with parameters"""
        class ParamStrategy:
            name = "Param Strategy"
            
            def __init__(self, period=20, threshold=0.5):
                self.period = period
                self.threshold = threshold
        
        StrategyRegistry.register(ParamStrategy)
        strategy = StrategyRegistry.load("Param Strategy", period=50, threshold=0.8)
        
        assert strategy.period == 50
        assert strategy.threshold == 0.8
    
    def test_load_not_found(self):
        """Load non-existent strategy"""
        with pytest.raises(ValueError, match="not found"):
            StrategyRegistry.load("Non Existent")
    
    def test_get_metadata(self):
        """Get strategy metadata"""
        meta = StrategyRegistry.get("Test Strategy A")
        
        assert meta is not None
        assert meta.name == "Test Strategy A"
        assert meta.version == "1.0.0"
    
    def test_get_metadata_dict(self):
        """Get metadata as dict"""
        meta = StrategyRegistry.get_metadata("Test Strategy B")
        
        assert meta is not None
        assert meta['name'] == "Test Strategy B"
        assert meta['category'] == "Test"
    
    def test_list_strategies(self):
        """List all strategies"""
        strategies = StrategyRegistry.list()
        
        assert len(strategies) >= 3
        assert "Test Strategy A" in strategies
        assert "Test Strategy B" in strategies
    
    def test_list_by_category(self):
        """List strategies by category"""
        strategies = StrategyRegistry.list(category="Test")
        
        assert len(strategies) >= 2
    
    def test_list_by_tags(self):
        """List strategies by tags"""
        strategies = StrategyRegistry.list(tags=["test"])
        
        assert len(strategies) >= 2
    
    def test_exists(self):
        """Check if strategy exists"""
        assert StrategyRegistry.exists("Test Strategy A") is True
        assert StrategyRegistry.exists("Non Existent") is False
    
    def test_unregister(self):
        """Unregister strategy"""
        StrategyRegistry.unregister("Test Strategy A")
        
        assert StrategyRegistry.exists("Test Strategy A") is False
        assert StrategyRegistry.count() == 2
    
    def test_count(self):
        """Count strategies"""
        count = StrategyRegistry.count()
        
        assert count >= 3
    
    def test_get_categories(self):
        """Get all categories"""
        categories = StrategyRegistry.get_categories()
        
        assert "Test" in categories
        assert "Decorated" in categories
    
    def test_search(self):
        """Search strategies"""
        results = StrategyRegistry.search("test")
        
        assert len(results) >= 2
        assert "Test Strategy A" in results
    
    def test_search_description(self):
        """Search by description"""
        results = StrategyRegistry.search("unit tests")
        
        assert "Test Strategy A" in results
    
    def test_export_json(self):
        """Export registry as JSON"""
        json_str = StrategyRegistry.export_json()
        
        assert isinstance(json_str, str)
        
        data = json.loads(json_str)
        assert 'strategies' in data
        assert 'aliases' in data
        assert 'exported_at' in data
    
    def test_import_json(self):
        """Import registry from JSON"""
        # Export current
        json_str = StrategyRegistry.export_json()
        
        # Clear and import
        StrategyRegistry.reset()
        StrategyRegistry.import_json(json_str)
        
        # Should have metadata (but no class refs)
        assert StrategyRegistry.exists("Test Strategy A")


class TestStrategyDecorator:
    """Test @strategy decorator"""
    
    @pytest.fixture(autouse=True)
    def reset_registry(self):
        """Reset registry"""
        StrategyRegistry.reset()
        yield
    
    def test_decorator_with_params(self):
        """Decorator with custom params"""
        @strategy(name="Custom Name", version="2.0.0", category="Custom", tags=["a", "b"])
        class MyStrategy:
            description = "Custom strategy"
        
        meta = StrategyRegistry.get("Custom Name")
        
        assert meta is not None
        assert meta.version == "2.0.0"
        assert meta.category == "Custom"
        assert meta.tags == ["a", "b"]
    
    def test_decorator_defaults(self):
        """Decorator with defaults"""
        @strategy()
        class DefaultStrategy:
            name = "Default"
        
        meta = StrategyRegistry.get("Default")
        
        assert meta is not None
        assert meta.version == "1.0.0"
        assert meta.category == "General"


__all__ = [
    'TestStrategyMetadata',
    'TestStrategyRegistry',
    'TestStrategyDecorator'
]