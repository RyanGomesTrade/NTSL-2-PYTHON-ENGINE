# NTSL Compatibility Matrix

## Overview

This is the complete matrix of all NTSL features and their support level
in the The South Krenak NTSL Engine vs. the official Nelogica Profit Pro.

## Support Levels

| Level | Description |
|-------|-------------|
| FULL | Fully supported, matches official behavior |
| PARTIAL | Partially supported, with documented limitations |
| UNSUPPORTED | Not supported, will raise an error |
| PLANNED | Planned for future implementation |

## Matrix Summary

| Category | Full | Partial | Unsupported | Total |
|----------|------|---------|-------------|-------|
| syntax | 10 | 1 | 1 | 12 |
| types | 5 | 3 | 0 | 8 |
| declarations | 7 | 0 | 0 | 7 |
| operators | 10 | 0 | 0 | 10 |
| trading | 11 | 1 | 0 | 12 |
| indicators | 12 | 2 | 0 | 14 |
| plotting | 0 | 4 | 0 | 4 |
| calendar | 3 | 0 | 0 | 3 |
| series_ref | 2 | 0 | 0 | 2 |
| multi_asset | 1 | 2 | 0 | 3 |
| execution | 1 | 2 | 0 | 3 |
| constants | 6 | 0 | 0 | 6 |

## Detailed Matrix

### Syntax

| Feature | Level | Manual Section | Limitations |
|---------|-------|----------------|-------------|
| if-then-else | FULL | 5.1 | |
| for-to-do | FULL | 5.2 | |
| for-downto-do | FULL | 5.2 | |
| while-do | FULL | 5.3 | |
| repeat-until | FULL | 5.4 | |
| begin-end-block | FULL | 2.3 | |
| assignment | FULL | 4.1 | |
| semicolon-terminator | FULL | 2.3 | |
| function-call-no-parens | FULL | 14.1 | Only for trading functions with all-optional params |
| comments | FULL | 2.3 | |
| string-concatenation | PARTIAL | 6.1 | Cannot concatenate with non-string types in all contexts |
| block-builder | UNSUPPORTED | 12 | Visual block builder is a Profit Pro GUI feature |

### Types

| Feature | Level | Manual Section | Limitations |
|---------|-------|----------------|-------------|
| type-float | FULL | 4.1 | |
| type-integer | FULL | 4.1 | |
| type-boolean | FULL | 4.1 | |
| type-serie | FULL | 4.2 | |
| type-string | PARTIAL | 4.4 | Limited arithmetic; used for Asset names and PlotText |
| type-ativo | PARTIAL | 4.4 | Declared as String; Asset() returns a handle |
| type-array | PARTIAL | 4.3 | Static arrays parsed, runtime limited, no multi-dim |
| implicit-float-to-int | FULL | 4.1 | |
| implicit-serie-to-float | FULL | 4.2 | |

### Trading

| Feature | Level | Manual Section | Limitations |
|---------|-------|----------------|-------------|
| buy-at-market | FULL | 14.1 | |
| buy-limit | FULL | 14.2 | |
| buy-stop | FULL | 14.6 | |
| sell-at-market | FULL | 14.28 | |
| sell-short | FULL | 14.25-27 | |
| buy-to-cover | FULL | 14.7-9 | |
| sell-to-cover | FULL | 14.28-30 | |
| close-position | FULL | 14.11 | |
| reverse-position | FULL | 14.21 | |
| position-info | FULL | 14.14-19 | |
| cancel-pending | FULL | 14.10 | |
| send-order | PARTIAL | 14.31 | Requires custom order routing configuration |

### Indicators

| Feature | Level | Limitations |
|---------|-------|-------------|
| ind-moving-average | FULL | |
| ind-rsi | FULL | |
| ind-macd | FULL | |
| ind-bollinger | FULL | |
| ind-atr | FULL | |
| ind-adx | FULL | |
| ind-stochastic | FULL | |
| ind-crossover | FULL | |
| ind-highest-lowest | FULL | |
| ind-ichimoku | FULL | |
| ind-parabolic-sar | FULL | |
| ind-options-greeks | PARTIAL | Requires options market data feed |
| ind-agression | PARTIAL | Requires real-time agression data feed |

### Multi-Asset

| Feature | Level | Limitations |
|---------|-------|-------------|
| asset-limit-30 | FULL | Maximum 30 assets enforced |
| asset-declaration | PARTIAL | Requires market data subscription per asset |
| asset-member-access | PARTIAL | Requires real-time or historical data |

### Execution

| Feature | Level | Limitations |
|---------|-------|-------------|
| backtest-ohlc | FULL | |
| backtest-tick-to-tick | PARTIAL | Requires tick-level historical data |
| bar-reprocessing | PARTIAL | Backtest processes once; real-time reprocesses |
| automation-execution | PARTIAL | Requires broker adapter and real-time feed |

### Constants

| Feature | Level | Limitations |
|---------|-------|-------------|
| color-constants | FULL | |
| order-side-constants | FULL | |
| order-type-constants | FULL | |
| option-constants | FULL | |
| feed-constants | FULL | |
| math-constants | FULL | |

### Plotting

| Feature | Level | Limitations |
|---------|-------|-------------|
| plot-functions | PARTIAL | Stored as metadata, not rendered in backtest |
| paint-bar | PARTIAL | Stored as metadata |
| plot-style | PARTIAL | Stored as metadata, applied only in Profit Pro |
| horizontal-vertical-lines | PARTIAL | Stored as metadata |

### Unsupported

| Feature | Level | Migration |
|---------|-------|-----------|
| block-builder | UNSUPPORTED | Write NTSL code manually |
| screening | UNSUPPORTED | Run the strategy once per symbol |
