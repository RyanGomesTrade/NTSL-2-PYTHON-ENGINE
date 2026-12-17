# NTSL Standard Library Compatibility Report

## Summary

| Metric | Value |
|--------|-------|
| Manual functions | 391 |
| Stdlib functions | 398 |
| Missing from stdlib | 0 |
| Extra (aliases) | 7 |
| **Coverage** | **100%** |

## Categories

| Category | Count |
|----------|-------|
| bar_info | 16 |
| calendar | 35 |
| indicator | 179 |
| math | 32 |
| pattern | 8 |
| plotting | 22 |
| price | 17 |
| series_ref | 21 |
| trading | 40 |
| utility | 6 |
| volume | 22 |
| **Total** | **398** |

## Trading Functions (Mapped to South Krenak)

| NTSL Function | Category | Signature | South Krenak Mapping |
|---------------|----------|-----------|----------------|
| BuyAtMarket | trading | (Float?) | Order market buy |
| BuyLimit | trading | (Float, Float?) | Order limit buy |
| BuyStop | trading | (Float, Float?) | Order stop buy |
| BuyToCoverAtMarket | trading | (Float?) | Close short, market |
| BuyToCoverLimit | trading | (Float, Float?) | Close short, limit |
| BuyToCoverStop | trading | (Float, Float?) | Close short, stop |
| SellAtMarket | trading | (Float?) | Order market sell |
| SellShortAtMarket | trading | (Float?) | Open short, market |
| SellShortLimit | trading | (Float, Float?) | Open short, limit |
| SellShortStop | trading | (Float, Float?) | Open short, stop |
| SellToCoverAtMarket | trading | (Float?) | Close long, market |
| SellToCoverLimit | trading | (Float, Float?) | Close long, limit |
| SellToCoverStop | trading | (Float, Float?) | Close long, stop |
| ClosePosition | trading | () | Close all positions |
| ReversePosition | trading | (Float?) | Reverse current position |
| CancelPendingOrders | trading | () | Cancel pending orders |
| SendOrder | trading | (..) | Send custom order |
| Position | trading | () | Current position qty |
| PositionQty | trading | () | Current position qty (alias) |
| BuyPosition | trading | () | Buy position qty |
| SellPosition | trading | () | Sell position qty |
| BuyPositionQty | trading | () | Buy position qty |
| SellPositionQty | trading | () | Sell position qty |
| BuyPrice | trading | () | Buy price |
| SellPrice | trading | () | Sell price |
| IsBought | trading | () | Is position long |
| IsSold | trading | () | Is position short |
| HasPosition | trading | () | Has any position |
| HasPendingOrders | trading | () | Has pending orders |
| Lote | price | (String) | Contract lot size |

## Key Indicators

| NTSL Function | Signature | Description |
|---------------|-----------|-------------|
| Media | (Integer, Serie) | Simple Moving Average |
| MediaExp | (Integer, Serie) | Exponential Moving Average |
| RSI | (Integer, Serie?) | Relative Strength Index |
| ATR / AvgTrueRange | (Integer) | Average True Range |
| MACD | (Integer, Integer, Integer, Serie?) | MACD |
| ADX | (Integer) | Average Directional Index |
| BollingerBands | (Integer, Float, Serie?) | Bollinger Bands |
| ParabolicSAR | (Float, Float) | Parabolic SAR |
| Stochastic | (..) | Stochastic Oscillator |
| IchimokuCloud | (Integer, Integer, Integer, Integer) | Ichimoku Cloud |
| Highest | (Integer, Serie) | Highest value in period |
| Lowest | (Integer, Serie) | Lowest value in period |
| HighestBar | (Serie, Integer) | Bar index of highest |
| LowestBar | (Serie, Integer) | Bar index of lowest |
| CurrentBar | () | Current bar number |
| CrossOver | (Serie, Serie) | Crossover detection |
| CrossUnder | (Serie, Serie) | Crossunder detection |

## Calendar Functions

| Function | Return | Description |
|----------|--------|-------------|
| Date | Integer | Current date |
| Time | Integer | Current time |
| CurrentDate | Integer | Current date |
| CurrentTime | Integer | Current time |
| DayOfWeek | Integer | Day of week |
| DayOfMonth | Integer | Day of month |
| Month | Integer | Current month |
| Year | Integer | Current year |
| Monday..Sunday | Boolean | Day of week checks |
| Today | Integer | Today's date |
| Yesterday | Integer | Yesterday's date |

## Math Functions

| Function | Signature | Description |
|----------|-----------|-------------|
| Abs | (Float) | Absolute value |
| Sqrt | (Float) | Square root |
| Power | (Float, Float) | Power |
| PowerF | (Float, Float) | Power (Float) |
| Exp | (Float) | Exponential |
| Log | (Float) | Logarithm |
| LogN | (Float) | Natural log |
| Sin / Cos / Tan | (Float) | Trigonometric |
| Ceiling / Floor | (Float) | Rounding |
| Round | (Float) | Rounding |
| Max / Min | (Float, Float) | Max/Min |
| Mod | (Float, Float) | Modulo |
| GCD | (Float, Float) | Greatest Common Divisor |
| Factorial | (Integer) | Factorial |
| Permutation | (Integer, Integer) | Permutation |
| Combination | (Integer, Integer) | Combination |
| Sign | (Float) | Sign of value |
| Random | (Float) | Random number |

## Extra Aliases (not in manual but kept for compatibility)

| Alias | Canonical |
|-------|-----------|
| asset | (price helper) |
| atr | AvgTrueRange |
| mediamovel | Media |
| mom | Momentum |
| sellatmarket | SellAtMarket (capitalization) |
| stochastic | SlowStochastic |
| volatilityvol | Volatility |
