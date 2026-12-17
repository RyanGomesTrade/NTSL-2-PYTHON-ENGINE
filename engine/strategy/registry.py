"""
Strategy Registry - Automatic Strategy Registration and Management

Central registry for all strategies with:
- Automatic registration via decorator
- Strategy discovery by name
- Strategy metadata (description, parameters, version)
- Strategy versioning
- Strategy validation
- Strategy loading/unloading
- Multi-strategy orchestration support

Usage:
    @StrategyRegistry.register
    class EMACrossStrategy(Strategy):
        name = "EMA Cross"
        version = "1.0.0"
        description = "Simple EMA crossover strategy"
        
    # Or manual registration
    StrategyRegistry.register(MyStrategy)
    
    # Load by name
    strategy = StrategyRegistry.load("EMA Cross")
    
    # List all strategies
    strategies = StrategyRegistry.list()
    
    # Get metadata
    meta = StrategyRegistry.get_metadata("EMA Cross")
"""
from typing import Dict, List, Optional, Type, Any, Literal
from dataclasses import dataclass, field
from datetime import datetime
import json


@dataclass
class StrategyMetadata:
    """
    Strategy metadata.
    
    Properties:
        name: Strategy name
        class_ref: Reference to strategy class
        version: Version string (semver)
        description: Strategy description
        author: Strategy author
        created_at: Creation timestamp
        updated_at: Last update timestamp
        parameters: Parameter schema
        tags: Strategy tags
        category: Strategy category
        min_capital: Minimum capital required
        supported_symbols: Supported symbols
        supported_timeframes: Supported timeframes
        risk_level: Risk level (LOW/MEDIUM/HIGH)
        expected_sharpe: Expected Sharpe ratio
        expected_drawdown: Expected max drawdown
    """
    name: str = ""
    class_ref: Optional[Type] = None
    version: str = "1.0.0"
    description: str = ""
    author: str = ""
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    parameters: Dict[str, Any] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)
    category: str = ""
    min_capital: float = 0.0
    supported_symbols: List[str] = field(default_factory=list)
    supported_timeframes: List[str] = field(default_factory=list)
    risk_level: Literal["LOW", "MEDIUM", "HIGH"] = "MEDIUM"
    expected_sharpe: Optional[float] = None
    expected_drawdown: Optional[float] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'name': self.name,
            'version': self.version,
            'description': self.description,
            'author': self.author,
            'category': self.category,
            'tags': self.tags,
            'risk_level': self.risk_level,
            'supported_symbols': self.supported_symbols,
            'supported_timeframes': self.supported_timeframes
        }
    
    def to_json(self) -> str:
        """Convert to JSON"""
        return json.dumps(self.to_dict(), indent=2, default=str)


class StrategyRegistry:
    """
    Central strategy registry.
    
    Singleton pattern - single registry instance.
    
    Features:
        - Automatic registration via decorator
        - Manual registration
        - Strategy discovery by name
        - Metadata management
        - Versioning
        - Validation
        - Multi-strategy support
    
    Usage:
        @StrategyRegistry.register
        class EMACrossStrategy(Strategy):
            name = "EMA Cross"
            version = "1.0.0"
            
        # Or
        StrategyRegistry.register(MyStrategy)
        
        # Load
        strategy = StrategyRegistry.load("EMA Cross")
        
        # List
        strategies = StrategyRegistry.list()
    """
    
    _instance: Optional['StrategyRegistry'] = None
    _strategies: Dict[str, StrategyMetadata] = {}
    _aliases: Dict[str, str] = {}  # alias -> canonical name
    
    def __new__(cls):
        """Singleton instance"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    @classmethod
    def reset(cls):
        """Reset registry (for testing)"""
        cls._instance = None
        cls._strategies = {}
        cls._aliases = {}
    
    @classmethod
    def register(cls, strategy_class: Type) -> Type:
        """
        Register a strategy.
        
        Can be used as decorator or method.
        
        Args:
            strategy_class: Strategy class to register
            
        Returns:
            Same strategy class (for decorator usage)
            
        Example:
            @StrategyRegistry.register
            class EMACrossStrategy(Strategy):
                name = "EMA Cross"
                version = "1.0.0"
                description = "EMA crossover strategy"
        """
        # Extract metadata from class
        name = getattr(strategy_class, 'name', strategy_class.__name__)
        version = getattr(strategy_class, 'version', '1.0.0')
        description = getattr(strategy_class, 'description', '')
        author = getattr(strategy_class, 'author', '')
        category = getattr(strategy_class, 'category', 'General')
        tags = getattr(strategy_class, 'tags', [])
        parameters = getattr(strategy_class, 'parameters', {})
        min_capital = getattr(strategy_class, 'min_capital', 0.0)
        supported_symbols = getattr(strategy_class, 'supported_symbols', [])
        supported_timeframes = getattr(strategy_class, 'supported_timeframes', [])
        risk_level = getattr(strategy_class, 'risk_level', 'MEDIUM')
        expected_sharpe = getattr(strategy_class, 'expected_sharpe', None)
        expected_drawdown = getattr(strategy_class, 'expected_drawdown', None)
        
        # Create metadata
        metadata = StrategyMetadata(
            name=name,
            class_ref=strategy_class,
            version=version,
            description=description,
            author=author,
            created_at=datetime.now(),
            updated_at=datetime.now(),
            parameters=parameters,
            tags=tags,
            category=category,
            min_capital=min_capital,
            supported_symbols=supported_symbols,
            supported_timeframes=supported_timeframes,
            risk_level=risk_level,
            expected_sharpe=expected_sharpe,
            expected_drawdown=expected_drawdown
        )
        
        # Register
        cls._strategies[name] = metadata
        
        # Add aliases
        class_name = strategy_class.__name__
        if class_name != name:
            cls._aliases[class_name] = name
        
        # Add common aliases
        name_lower = name.lower().replace(' ', '_').replace('-', '_')
        cls._aliases[name_lower] = name
        
        return strategy_class
    
    @classmethod
    def load(cls, name: str, **kwargs) -> Any:
        """
        Load a strategy by name.
        
        Args:
            name: Strategy name or alias
            **kwargs: Parameters to pass to strategy constructor
            
        Returns:
            Strategy instance
            
        Raises:
            ValueError: If strategy not found
        """
        # Resolve alias
        canonical_name = cls._aliases.get(name, name)
        
        if canonical_name not in cls._strategies:
            available = list(cls._strategies.keys())
            raise ValueError(f"Strategy '{name}' not found. Available: {available}")
        
        metadata = cls._strategies[canonical_name]
        
        if metadata.class_ref is None:
            raise ValueError(f"Strategy '{canonical_name}' has no class reference")
        
        # Instantiate
        strategy = metadata.class_ref(**kwargs)
        
        return strategy
    
    @classmethod
    def get(cls, name: str) -> Optional[StrategyMetadata]:
        """
        Get strategy metadata by name.
        
        Args:
            name: Strategy name or alias
            
        Returns:
            StrategyMetadata or None
        """
        canonical_name = cls._aliases.get(name, name)
        return cls._strategies.get(canonical_name)
    
    @classmethod
    def get_metadata(cls, name: str) -> Optional[Dict[str, Any]]:
        """
        Get strategy metadata as dict.
        
        Args:
            name: Strategy name or alias
            
        Returns:
            Metadata dict or None
        """
        metadata = cls.get(name)
        return metadata.to_dict() if metadata else None
    
    @classmethod
    def list(cls, category: Optional[str] = None, tags: Optional[List[str]] = None) -> List[str]:
        """
        List registered strategies.
        
        Args:
            category: Filter by category
            tags: Filter by tags (must have all tags)
            
        Returns:
            List of strategy names
        """
        names = list(cls._strategies.keys())
        
        if category:
            names = [n for n in names if cls._strategies[n].category == category]
        
        if tags:
            names = [n for n in names if all(t in cls._strategies[n].tags for t in tags)]
        
        return names
    
    @classmethod
    def list_metadata(cls, category: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        List strategy metadata.
        
        Args:
            category: Filter by category
            
        Returns:
            List of metadata dicts
        """
        names = cls.list(category=category)
        return [cls._strategies[n].to_dict() for n in names]
    
    @classmethod
    def exists(cls, name: str) -> bool:
        """
        Check if strategy exists.
        
        Args:
            name: Strategy name or alias
            
        Returns:
            True if exists
        """
        canonical_name = cls._aliases.get(name, name)
        return canonical_name in cls._strategies
    
    @classmethod
    def unregister(cls, name: str):
        """
        Unregister a strategy.
        
        Args:
            name: Strategy name
        """
        canonical_name = cls._aliases.get(name, name)
        
        if canonical_name in cls._strategies:
            # Remove aliases
            metadata = cls._strategies[canonical_name]
            aliases_to_remove = [k for k, v in cls._aliases.items() if v == canonical_name]
            for alias in aliases_to_remove:
                del cls._aliases[alias]
            
            # Remove strategy
            del cls._strategies[canonical_name]
    
    @classmethod
    def count(cls) -> int:
        """
        Get number of registered strategies.
        
        Returns:
            Strategy count
        """
        return len(cls._strategies)
    
    @classmethod
    def get_categories(cls) -> List[str]:
        """
        Get all strategy categories.
        
        Returns:
            List of unique categories
        """
        return list(set(m.category for m in cls._strategies.values()))
    
    @classmethod
    def search(cls, query: str) -> List[str]:
        """
        Search strategies by name or description.
        
        Args:
            query: Search query
            
        Returns:
            List of matching strategy names
        """
        query_lower = query.lower()
        matches = []
        
        for name, metadata in cls._strategies.items():
            if (query_lower in name.lower() or
                query_lower in metadata.description.lower() or
                any(query_lower in tag.lower() for tag in metadata.tags)):
                matches.append(name)
        
        return matches
    
    @classmethod
    def export_json(cls) -> str:
        """
        Export registry as JSON.
        
        Returns:
            JSON string
        """
        data = {
            'strategies': {name: meta.to_dict() for name, meta in cls._strategies.items()},
            'aliases': cls._aliases,
            'exported_at': datetime.now().isoformat()
        }
        return json.dumps(data, indent=2, default=str)
    
    @classmethod
    def import_json(cls, json_str: str):
        """
        Import registry from JSON.
        
        Args:
            json_str: JSON string
            
        Note:
            Only imports metadata, not class references.
            Classes must be loaded separately.
        """
        data = json.loads(json_str)
        
        for name, meta_dict in data.get('strategies', {}).items():
            if name in cls._strategies:
                # Update existing
                existing = cls._strategies[name]
                for key, value in meta_dict.items():
                    if key != 'class_ref':
                        setattr(existing, key, value)
                existing.updated_at = datetime.now()
            else:
                # Create new (without class ref)
                meta_copy = {k: v for k, v in meta_dict.items() if k != 'class_ref' and k != 'name'}
                metadata = StrategyMetadata(
                    name=name,
                    class_ref=None,
                    **meta_copy
                )
                cls._strategies[name] = metadata
        
        # Restore aliases
        cls._aliases.update(data.get('aliases', {}))


# ============================================================================
# DECORATOR
# ============================================================================

def strategy(name: Optional[str] = None, version: str = "1.0.0", 
             category: str = "General", tags: List[str] = None):
    """
    Strategy decorator with customization.
    
    Usage:
        @strategy(name="EMA Cross", version="1.0.0", category="Trend Following")
        class EMACrossStrategy(Strategy):
            ...
    """
    def decorator(cls):
        # Set attributes if not present
        if name and not hasattr(cls, 'name'):
            setattr(cls, 'name', name)
        if not hasattr(cls, 'version'):
            setattr(cls, 'version', version)
        if category and not hasattr(cls, 'category'):
            setattr(cls, 'category', category)
        if tags and not hasattr(cls, 'tags'):
            setattr(cls, 'tags', tags)
        
        # Register
        return StrategyRegistry.register(cls)
    
    return decorator


__all__ = [
    'StrategyMetadata',
    'StrategyRegistry',
    'strategy'
]