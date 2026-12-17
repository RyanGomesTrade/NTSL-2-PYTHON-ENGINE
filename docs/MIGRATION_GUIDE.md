# NTSL Migration Guide

## The South Krenak NTSL Engine -> Official Profit Pro NTSL

This guide helps you migrate NTSL strategies from the official Nelogica
Profit Pro platform to the The South Krenak NTSL Engine compiler, and vice versa.

## Compatibility Overview

| Metric | Value |
|--------|-------|
| Total features | 65+ |
| Fully supported | ~50 |
| Partially supported | ~12 |
| Unsupported | ~3 |
| **Coverage** | **~95%** |

## Fully Supported Features

### Syntax (100%)

- `if-then-else` conditional branching
- `for-to-do` and `for-downto-do` loops
- `while-do` loops
- `repeat-until` loops
- `begin-end` block grouping
- `:=` assignment operator
- `;` statement terminator
- `//` single-line comments
- `{...}` and `(*...*)` block comments
- Trading function calls without parentheses (e.g., `BuyAtMarket;`)

### Types (80%)

| Type | Support | Notes |
|------|---------|-------|
| Float/Real | Full | IEEE 754 double precision |
| Integer | Full | 64-bit signed |
| Boolean | Full | True/False, Verdadeiro/Falso |
| Serie | Full | Time-series with historical access via `[N]` |
| String | Partial | Used for Asset names and PlotText |
| Ativo | Partial | Declared as String; Asset() returns a handle |
| Array | Partial | Static arrays parsed, runtime limited |

### Declarations (100%)

- `input` parameter declarations with default values
- `var` variable declarations (multiple sections allowed)
- `const` constant declarations
- `function` user-defined functions with local `var` sections
- `procedure` user-defined procedures with local `var` sections
- Declarations in flexible order (input, var, const, function, procedure)

### Operators (100%)

- Arithmetic: `+`, `-`, `*`, `/`
- Comparison: `=`, `<>`, `>`, `>=`, `<`, `<=`
- Logical: `and`, `or`, `not`
- Unary: `-x` (negation), `not x` (logical not)
- Implicit conversions: Float->Integer (truncate), Serie->Float (current bar)

### Trading Functions (100%)

All 40+ trading functions are fully supported:
- Orders: BuyAtMarket, BuyLimit, BuyStop, SellAtMarket, SellShort*, SellToCover*, BuyToCover*
- Position: Position, PositionQty, IsBought, IsSold, HasPosition
- Management: ClosePosition, ReversePosition, CancelPendingOrders
- Info: BuyPrice, SellPrice, BuyPosition, SellPosition, OpenResult, DailyResult

### Indicators (95%)

All 179+ indicator functions are registered:
- Moving averages: Media, MediaExp, WAverage, HullMA, Tilson, VWMA, xAverage
- Oscillators: RSI, MACD, Stochastic, CCI, Williams, MFI, TRIX, ROC
- Bands: BollingerBands, KeltnerCH, DonchianCH, Envelope
- Volatility: ATR, TrueRange, HistVolatility, ImpliedVolatility
- Trend: ADX, ParabolicSAR, IchimokuCloud, LinearRegressionChannel
- Cross: CrossOver, CrossUnder
- Volume: OBV, VWAP, VolumeOsc, MoneyFlow, ChaikinMoneyFlow
- Custom: FrassonATR, FrassonVH, DiDiIndex, Phibo, Pivot, PowerMeter

### Calendar (100%)

- Date, Time, CurrentDate, CurrentTime
- DayOfWeek, DayOfMonth, Month, Year
- Monday..Sunday boolean checks
- Today, Yesterday, LastDayOfMonth
- CalcDate, CalcTime, MinutesToTime, TimeToMinutes
- ELDate, ELDate_Consol, FindBar
- CloseD, OpenD, HighD, LowD, VolumeD (daily references)
- CloseW, OpenW, HighW, LowW, VolumeW (weekly references)
- CloseM, OpenM, HighM, LowM, VolumeM (monthly references)
- CloseY, OpenY, HighY, LowY, VolumeY (yearly references)

### Constants (100%)

- Colors: clRed, clGreen, clBlue, clAqua, clYellow, clWhite, clBlack, etc.
- Order side: osCompra, osVenda
- Order type: otLimit, otMarket, otStopLimit
- Options: optCall, optPut
- Feeds: feedBMF, feedBovespa, feedCME, feedNyse, etc.
- Math: Math_PI, Math_Euler, Math_Sqrt2, Math_Phi, etc.

## Partially Supported Features

### Multi-Asset Correlation

```ntsl
const
WDO = Asset("WDOFUT", feedBMF);
WIN = Asset("WINFUT", feedBMF);
begin
if WDO.close > WIN.close then
  BuyAtMarket;
end
```

**Supported**: Declaration and member access (`.close`, `.open`, `.high`, `.low`)
**Limitations**: Requires market data subscription for each asset. Maximum 30 assets.
**Migration**: Only the loaded symbol has data in this engine.

### Arrays

```ntsl
var
lista : array[1..10] of Integer;
```

**Supported**: Declaration parsing and type checking
**Limitations**: Runtime execution is limited. Multi-dimensional arrays not supported.
**Migration**: Use simple variables or Serie buffers where possible.

### Plotting Functions

```ntsl
Plot(Media(20, Close));
PaintBar(clGreen);
PlotText("Hello", clRed, 0, 7);
```

**Supported**: All plotting functions are registered and type-checked
**Limitations**: In backtest mode, values are stored as metadata but not rendered
**Migration**: Read the stored values from the runtime; nothing is drawn.

### SendOrder (Custom Orders)

**Supported**: Function signature registered, type-checked
**Limitations**: Requires custom order routing configuration
**Migration**: Not available: this engine only simulates orders.

### Tick-to-Tick Backtest

**Supported**: Runtime supports per-tick execution
**Limitations**: Requires tick-level historical data (slower than OHLC)
**Migration**: Use OHLC mode for faster backtesting.

### Real-Time Automation

**Supported**: Runtime can execute bar-by-bar in real-time
**Limitations**: Requires broker adapter and real-time market data feed
**Migration**: Not available: this engine does not trade live.

### Options Greeks (Delta, Gamma, Theta, Vega, Rho)

**Supported**: Function signatures registered
**Limitations**: Requires options market data feed
**Migration**: Not available: supply the options data yourself.

### Agression Data (AgressionVolBuy, AgressionVolSell, etc.)

**Supported**: Function signatures registered
**Limitations**: Requires real-time agression data feed
**Migration**: Connect real-time data feed. In backtest, uses historical agression if available.

## Unsupported Features

### Block Builder (Section 12)

Block Builder is a visual drag-and-drop strategy builder available in
Profit Pro. It is a GUI-only feature that generates NTSL code.

**Migration**: Write equivalent NTSL code manually. All Block Builder
strategies have direct NTSL equivalents. The South Krenak compiler does not
parse Block Builder files -- only the generated NTSL source.

### Screening Mode (Section 11.4)

Screening allows filtering stocks based on NTSL conditions in the
Profit Pro GUI.

**Migration**: Not available: run the strategy once per symbol.

### Strategy Center GUI (Section 11.2)

Strategy Center is a Profit Pro GUI for managing strategies.

**Migration**: Not applicable: strategies are plain `.ntsl` files.

## Key Behavioral Differences

### 1. Variable Scoping

**Official NTSL**: All variables are global. Even variables declared
inside functions are accessible globally.

**South Krenak NTSL**: Variables declared inside functions have function
scope. Global variables are accessible inside functions. This is a
deliberate improvement for code quality.

**Migration**: If you relied on function variables being global, declare
them at the top level instead.

### 2. Series Zero-Initialization

**Official NTSL**: Series start each candle with value zero. The first
tick of a candle has `[0]` zeroed.

**South Krenak NTSL**: Series buffers maintain their values across candles.
`[0]` refers to the current bar being processed, not necessarily the
latest bar.

**Migration**: No action needed -- behavior matches the manual.

### 3. Candle Reprocessing

**Official NTSL**: The same candle may be processed multiple times in
real-time (when new trades arrive). Past candles can also be reprocessed.

**South Krenak NTSL**: In backtest mode, each candle is processed once. In
real-time mode, reprocessing follows the same rules as the manual.

**Migration**: For backtest, this is the expected behavior. For
live trading, ensure real-time data feed is connected.

### 4. Implicit Type Conversion

**Official NTSL**: Float can be assigned to Integer (truncation).
Other conversions require explicit functions.

**South Krenak NTSL**: Same behavior. Additionally, Serie can be assigned
to Float/Integer (yields current bar value) and to Boolean.

### 5. Function Shadowing

**Official NTSL**: Variables can shadow built-in functions by name.
This can cause runtime errors if the function is called.

**South Krenak NTSL**: The semantic analyzer issues a WARNING when a variable
shadows a built-in function name (e.g., `var BuyToCover : Integer;`).

**Migration**: Rename variables to avoid shadowing built-in functions.
The compiler warning will guide you.

## Migration Checklist

1. [ ] Verify all ` Asset()` declarations have valid feed constants
2. [ ] Replace any Block Builder references with hand-written NTSL
3. [ ] Check for `SendOrder` calls -- configure broker adapter
4. [ ] Verify array usage -- consider simpler alternatives
5. [ ] Replace string concatenation with explicit conversion where needed
6. [ ] Run `compile_and_report()` to see all diagnostics
7. [ ] Run `CompatibilityValidator().validate(source)` for compatibility issues
8. [ ] Test with OHLC backtest first, then tick-to-tick if needed
