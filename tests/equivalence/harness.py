"""Shared harness for the South Krenak <-> Profit Pro equivalence test suite.

This module has three jobs:

1. Run a real NTSL script (source text) over a real historical candle
   series through the ACTUAL South Krenak compile+runtime path (the same
   Lexer/Parser/SemanticAnalyzer/DiagnosticsEngine/NTSLRuntime pipeline a
   real backtest uses - not a simplified stand-in), and record every
   fill via NTSLRuntime.register_fill_callback() into a trade list and a
   bar-by-bar equity curve.

2. Load a Profit Pro reference (profit_trades.csv / profit_summary.json)
   for a given test case, WHEN ONE HAS BEEN SUPPLIED. There is currently
   no real Profit Pro export in this repository - see the development history.
   When a case has no reference yet, comparison functions say so
   explicitly (`reference_available=False`) rather than silently
   reporting a pass.

3. Diff a South Krenak run against a Profit reference trade-by-trade and
   report the FIRST divergence (entry time, exit time, direction, entry
   price, exit price, P&L), matching the format used throughout this
   project's manual-vs-South Krenak validation.
"""
from __future__ import annotations

import csv
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.ntsl.lexer import Lexer
from engine.ntsl.parser import Parser
from engine.ntsl.semantic import SemanticAnalyzer
from engine.ntsl.diagnostics_engine import DiagnosticsEngine
from engine.ntsl.runtime import NTSLRuntime, RuntimeConfig, FillEvent
from engine.ntsl.ast_nodes import ProgramNode
from engine.execution.models import Candle, CandleTimeframe

CASES_DIR = Path(__file__).resolve().parent / "cases"
SHARED_DATA_DIR = Path(__file__).resolve().parent / "data"

_TIMEFRAME_MAP = {
    "M1": CandleTimeframe.M1, "M5": CandleTimeframe.M5, "M15": CandleTimeframe.M15,
    "M30": CandleTimeframe.M30, "H1": CandleTimeframe.H1, "H4": CandleTimeframe.H4,
    "D1": CandleTimeframe.D1, "W1": CandleTimeframe.W1, "MN": CandleTimeframe.MN,
}


# ---------------------------------------------------------------------------
# Compilation (mirrors the backtesting.py bridge (not in this repository)._compile_ntsl -
# the real, DiagnosticsEngine-gated path fixed in an earlier round, not a
# simplified stand-in)
# ---------------------------------------------------------------------------

class NTSLCompileError(Exception):
    """Raised when a test case's strategy.ntsl fails to compile - this is
    itself a real finding (a script the suite expects to run couldn't),
    not just test-harness plumbing."""


def compile_ntsl(source: str) -> ProgramNode:
    lexer = Lexer(source)
    tokens = lexer.tokenize()
    parser = Parser(tokens, lexer.diagnostics)
    program = parser.parse_program()

    analyzer = SemanticAnalyzer(lexer.diagnostics)
    analyzer.analyze(program)

    diag_engine = DiagnosticsEngine(source)
    report = diag_engine.build_report(lexer.diagnostics)
    if report.has_errors:
        raise NTSLCompileError(diag_engine.format_report(report))
    return program


# ---------------------------------------------------------------------------
# Candle loading
# ---------------------------------------------------------------------------

def load_candles(csv_path: Path, symbol: str, timeframe: str = "M1") -> List[Candle]:
    """Load the canonical candle CSV (timestamp,open,high,low,close,volume)
    produced by data/prepare_data.py."""
    tf = _TIMEFRAME_MAP[timeframe]
    candles: List[Candle] = []
    with open(csv_path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            candles.append(Candle(
                symbol=symbol,
                timeframe=tf,
                timestamp=datetime.fromisoformat(row["timestamp"]),
                open=Decimal(row["open"]),
                high=Decimal(row["high"]),
                low=Decimal(row["low"]),
                close=Decimal(row["close"]),
                volume=Decimal(row["volume"]),
            ))
    return candles


# ---------------------------------------------------------------------------
# Trade recording
# ---------------------------------------------------------------------------

@dataclass
class Trade:
    """One complete round trip (flat -> position -> flat), built by
    pairing FillEvents in KrenakTradeRecorder. Mirrors the fields a
    Profit Pro trade report exposes, for a direct field-by-field diff."""

    direction: str  # "compra" (long) or "venda" (short)
    entry_time: datetime
    entry_price: Decimal
    exit_time: Optional[datetime]
    exit_price: Optional[Decimal]
    quantity: Decimal
    pnl: Decimal


@dataclass
class RunResult:
    trades: List[Trade] = field(default_factory=list)
    equity_curve: List[Decimal] = field(default_factory=list)  # one point per bar
    fills: List[FillEvent] = field(default_factory=list)
    compile_error: Optional[str] = None

    @property
    def net_profit(self) -> Decimal:
        return sum((t.pnl for t in self.trades), Decimal("0"))

    @property
    def final_equity(self) -> Decimal:
        return self.equity_curve[-1] if self.equity_curve else Decimal("0")

    @property
    def max_drawdown(self) -> Decimal:
        """Largest peak-to-trough drop in the equity curve (positive
        number, e.g. 500 means the curve fell 500 below its running
        peak at some point)."""
        peak = Decimal("-Infinity")
        worst = Decimal("0")
        for point in self.equity_curve:
            peak = max(peak, point)
            worst = max(worst, peak - point)
        return worst


class _TradeRecorder:
    """Pairs raw FillEvents into round-trip Trades by mirroring the same
    flat/long/short state machine Position.apply_fill() uses internally -
    generic enough for plain entries/exits AND same-bar reversals (a
    closing fill whose quantity exceeds the existing position immediately
    opens a new one in the other direction), which is what BuyAtMarket-
    after-SellShort-without-an-explicit-cover produces."""

    def __init__(self) -> None:
        self.trades: List[Trade] = []
        self.fills: List[FillEvent] = []
        self._side: Optional[str] = None  # "buy" (long) or "sell" (short)
        self._qty: Decimal = Decimal("0")
        self._entry_time = None
        self._entry_price: Decimal = Decimal("0")
        self._pnl_accum: Decimal = Decimal("0")

    def on_fill(self, event: FillEvent) -> None:
        self.fills.append(event)
        qty = event.quantity

        if self._qty == 0:
            # Flat -> opening a new position
            self._side = event.side
            self._qty = qty
            self._entry_time = event.timestamp
            self._entry_price = event.price
            self._pnl_accum = Decimal("0")
            return

        if event.side == self._side:
            # Adding to the existing position (pyramiding) - re-average
            # the entry price so a later close reports one blended entry,
            # same convention Position.apply_fill() itself uses.
            total_qty = self._qty + qty
            self._entry_price = (
                (self._entry_price * self._qty) + (event.price * qty)
            ) / total_qty
            self._qty = total_qty
            return

        # Opposite side: reduces (or reverses) the existing position.
        closing_qty = min(qty, self._qty)
        self._pnl_accum += event.realized_pnl
        remaining = self._qty - closing_qty

        if remaining == 0:
            self.trades.append(Trade(
                direction="compra" if self._side == "buy" else "venda",
                entry_time=self._entry_time,
                entry_price=self._entry_price,
                exit_time=event.timestamp,
                exit_price=event.price,
                quantity=self._qty,
                pnl=self._pnl_accum,
            ))
            self._side = None
            self._qty = Decimal("0")
            self._pnl_accum = Decimal("0")

            leftover = qty - closing_qty
            if leftover > 0:
                # Reversal: the excess of this same fill opens a fresh
                # position in the other direction.
                self._side = event.side
                self._qty = leftover
                self._entry_time = event.timestamp
                self._entry_price = event.price
                self._pnl_accum = Decimal("0")
        else:
            # Partial close: keep the trade open, just shrink its size.
            self._qty = remaining

    def finalize(self, last_close: Decimal, last_timestamp) -> None:
        """If a position is still open at the end of the run, record it
        as an OPEN trade (exit_time/exit_price=None, pnl=unrealized) so
        it still shows up in the comparison rather than vanishing."""
        if self._qty == 0:
            return
        if self._side == "buy":
            unrealized = (last_close - self._entry_price) * self._qty
        else:
            unrealized = (self._entry_price - last_close) * self._qty
        self.trades.append(Trade(
            direction="compra" if self._side == "buy" else "venda",
            entry_time=self._entry_time,
            entry_price=self._entry_price,
            exit_time=None,
            exit_price=None,
            quantity=self._qty,
            pnl=self._pnl_accum + unrealized,
        ))


# ---------------------------------------------------------------------------
# Running a case
# ---------------------------------------------------------------------------

def run_strategy(
    source: str,
    candles: List[Candle],
    *,
    initial_capital: Decimal = Decimal("100000"),
    default_quantity: Decimal = Decimal("1"),
    max_bars_back: int = 2000,
    flatten_at_session_end: bool = False,
    session_end_time: int = 1758,
) -> RunResult:
    """Compile and run an NTSL script over `candles` through the real
    South Krenak pipeline, returning the resulting trades + equity curve.

    flatten_at_session_end/session_end_time mirror Profit Pro's "Zerar
    Posicao" platform option (manual NTSL (Nelogica) ~line 1446) - see
    RuntimeConfig. Off by default, matching a case that doesn't set
    "flatten_at_session_end" in its config.json."""
    program = compile_ntsl(source)

    config = RuntimeConfig(
        initial_capital=initial_capital,
        default_quantity=default_quantity,
        max_bars_back=max_bars_back,
        total_bars=len(candles),
        flatten_at_session_end=flatten_at_session_end,
        session_end_time=session_end_time,
    )
    rt = NTSLRuntime(program, config)

    recorder = _TradeRecorder()
    rt.register_fill_callback(recorder.on_fill)

    equity_curve: List[Decimal] = []
    cumulative_realized = Decimal("0")
    seen_fills = 0
    last_close = Decimal("0")
    last_timestamp = None

    for candle in candles:
        rt.on_bar(candle)
        last_close = candle.close
        last_timestamp = candle.timestamp
        # Equity = cash (starting capital + realized P&L so far) + open
        # unrealized P&L on whatever position is held at this bar's close.
        while seen_fills < len(recorder.fills):
            cumulative_realized += recorder.fills[seen_fills].realized_pnl
            seen_fills += 1
        pos_side, pos_qty, pos_entry = recorder._side, recorder._qty, recorder._entry_price
        if pos_qty and pos_side == "buy":
            unrealized = (last_close - pos_entry) * pos_qty
        elif pos_qty and pos_side == "sell":
            unrealized = (pos_entry - last_close) * pos_qty
        else:
            unrealized = Decimal("0")
        equity_curve.append(initial_capital + cumulative_realized + unrealized)

    recorder.finalize(last_close, last_timestamp)

    return RunResult(trades=recorder.trades, equity_curve=equity_curve, fills=recorder.fills)


# ---------------------------------------------------------------------------
# Warm-up / comparison window (Round 21 - see the development history's EMA
# cold-start finding)
# ---------------------------------------------------------------------------

def filter_comparison_window(
    result: RunResult,
    comparison_start: Optional[datetime] = None,
    comparison_end: Optional[datetime] = None,
) -> RunResult:
    """Trim `result.trades` down to the official comparison window,
    dropping any trade that opened during a warm-up prefix (or after an
    optional comparison_end).

    IMPORTANT: this does NOT re-run the strategy - `run_strategy` must
    already have been called on the FULL candle series (warm-up +
    comparison window) so indicators are genuinely seeded from real
    prior history and position state carries correctly across the
    boundary (see NTSLRuntime's `_ema` docstring: it recomputes over
    whatever history is actually in the buffer, seeded from the oldest
    available bar - feed it only the comparison window and that oldest
    bar IS the seed, an artificial cold start). This function only
    decides which of the resulting trades count as "official" for
    reporting/comparison purposes - a trade that opened during warm-up
    is discarded even if some of ITS behavior was influenced by
    genuinely-warmed indicators, because a human reviewing the Profit
    Pro export never sees it (Profit's own export only covers the
    comparison period, not the warm-up prefix).

    equity_curve/fills are left untouched (full-period) - only the
    trade list used for reporting is windowed.
    """
    if comparison_start is None and comparison_end is None:
        return result
    kept = [
        t for t in result.trades
        if (comparison_start is None or t.entry_time >= comparison_start)
        and (comparison_end is None or t.entry_time <= comparison_end)
    ]
    return RunResult(trades=kept, equity_curve=result.equity_curve, fills=result.fills)


# ---------------------------------------------------------------------------
# Profit Pro reference loading (absent for every case until real exports
# are supplied - see the development history)
# ---------------------------------------------------------------------------

@dataclass
class ProfitReference:
    trades: List[Trade]
    summary: Dict[str, Any]


def load_profit_reference(case_dir: Path) -> Optional[ProfitReference]:
    trades_path = case_dir / "profit_trades.csv"
    summary_path = case_dir / "profit_summary.json"
    if not trades_path.exists():
        return None

    trades: List[Trade] = []
    with open(trades_path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            trades.append(Trade(
                direction=row["direction"],
                entry_time=datetime.fromisoformat(row["entry_time"]),
                entry_price=Decimal(row["entry_price"]),
                exit_time=datetime.fromisoformat(row["exit_time"]) if row.get("exit_time") else None,
                exit_price=Decimal(row["exit_price"]) if row.get("exit_price") else None,
                quantity=Decimal(row["quantity"]),
                pnl=Decimal(row["pnl"]),
            ))

    summary: Dict[str, Any] = {}
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

    return ProfitReference(trades=trades, summary=summary)


# ---------------------------------------------------------------------------
# Comparison / divergence reporting
# ---------------------------------------------------------------------------

_TRADE_FIELDS = ("direction", "entry_time", "entry_price", "exit_time", "exit_price", "quantity", "pnl")
_TIME_FIELDS = {"entry_time", "exit_time"}
_PRICE_FIELDS = {"entry_price", "exit_price", "pnl"}


def _format_delta(delta: Any) -> str:
    """Python's own timedelta repr normalizes negative durations into
    "-1 day, 23:59:59" for what is actually -1 second - mathematically
    correct, unreadable in a report meant for a human to scan. Print
    signed total seconds for timedeltas instead; anything else (e.g. a
    Decimal price delta) is left as-is."""
    if isinstance(delta, timedelta):
        secs = delta.total_seconds()
        return f"{secs:+.0f}s"
    return str(delta)


@dataclass
class FieldDiff:
    """One field's comparison for one trade. ALWAYS recorded, even when
    expected == actual exactly or the difference is within tolerance -
    tolerance classifies a difference, it never hides it (a diagnostic
    report that silently drops "close enough" values stops being a
    diagnostic report)."""

    field: str
    expected: Any
    actual: Any
    delta: Any = None  # timedelta or Decimal; None when expected == actual exactly
    within_tolerance: bool = True

    @property
    def exact(self) -> bool:
        return self.delta is None

    def status(self) -> str:
        if self.exact:
            return "exato"
        return "dentro da tolerancia" if self.within_tolerance else "DIVERGENTE"


@dataclass
class TradeDiff:
    """Comparison for one trade slot (1-based index into the longer of
    the two trade lists). profit_trade/krenak_trade is None when that
    side simply has no trade at this slot (a trade count mismatch) -
    that is itself shown, not silently skipped."""

    trade_index: int
    profit_trade: Optional[Trade]
    krenak_trade: Optional[Trade]
    fields: List[FieldDiff] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        if self.profit_trade is None or self.krenak_trade is None:
            return False
        return all(f.within_tolerance for f in self.fields)

    def format(self) -> str:
        if self.krenak_trade is None:
            return f"Trade {self.trade_index}: presente no Profit, AUSENTE no South Krenak. Profit={self.profit_trade}"
        if self.profit_trade is None:
            return f"Trade {self.trade_index}: presente no South Krenak, AUSENTE no Profit. South Krenak={self.krenak_trade}"
        lines = [f"Trade {self.trade_index}:"]
        for f in self.fields:
            delta_txt = f"  delta={_format_delta(f.delta)}" if f.delta is not None else ""
            lines.append(
                f"  {f.field}: Profit={f.expected}  South Krenak={f.actual}  [{f.status()}]{delta_txt}"
            )
        return "\n".join(lines)


@dataclass
class ComparisonReport:
    reference_available: bool
    case_name: str
    profit_count: int = 0
    krenak_count: int = 0
    trades: List[TradeDiff] = field(default_factory=list)

    @property
    def trade_count_match(self) -> bool:
        return self.profit_count == self.krenak_count

    @property
    def ok(self) -> bool:
        return self.reference_available and self.trade_count_match and all(t.ok for t in self.trades)

    @property
    def first_divergence(self) -> Optional[TradeDiff]:
        """First trade slot that isn't ok - kept for a short assertion
        message; format_full() below is the actual diagnostic report."""
        for t in self.trades:
            if not t.ok:
                return t
        return None

    def format_full(self) -> str:
        """Every trade, every field, always - the diagnostic report the
        user asked for. Use this instead of first_divergence whenever a
        human needs to actually look at the comparison."""
        lines = [
            self.case_name.upper(),
            f"Profit: {self.profit_count} operacoes | South Krenak: {self.krenak_count} operacoes"
            + ("" if self.trade_count_match else "  [NUMERO DE OPERACOES DIVERGENTE]"),
            "",
        ]
        for t in self.trades:
            lines.append(t.format())
            lines.append("")
        lines.append(
            "Todas as operacoes batem (exato ou dentro da tolerancia)." if self.ok
            else "Ha divergencia(s) fora da tolerancia - ver acima."
        )
        return "\n".join(lines)


def compare(
    case_name: str,
    result: RunResult,
    reference: Optional[ProfitReference],
    *,
    time_tolerance: timedelta = timedelta(0),
    price_tolerance: Decimal = Decimal(0),
) -> ComparisonReport:
    """Diff `result.trades` against a Profit reference trade-by-trade.

    Builds a full report over EVERY trade slot and EVERY field - never
    stops at the first mismatch, never drops a field just because it's
    within tolerance. time_tolerance/price_tolerance only classify each
    difference (exact / within tolerance / divergent); they never
    remove it from the report.

    time_tolerance/price_tolerance model real broker execution latency
    on a genuine market fill (queueing/network delay between the signal
    bar closing and the order actually landing) - NOT slack for runtime
    bugs. Default is zero tolerance (exact equality), matching every
    synthetic case's noise-free data; a real-export case (e.g. case 11)
    can opt into a small tolerance via its own config.json, sized from
    the actual observed residual on trades already confirmed correct
    (see the development history's Rodada 21 writeup). direction/quantity are
    always compared exactly - those should never legitimately differ.
    """
    if reference is None:
        return ComparisonReport(reference_available=False, case_name=case_name)

    report = ComparisonReport(
        reference_available=True,
        case_name=case_name,
        profit_count=len(reference.trades),
        krenak_count=len(result.trades),
    )

    n = max(len(result.trades), len(reference.trades))
    for i in range(n):
        krenak_trade = result.trades[i] if i < len(result.trades) else None
        profit_trade = reference.trades[i] if i < len(reference.trades) else None
        trade_diff = TradeDiff(trade_index=i + 1, profit_trade=profit_trade, krenak_trade=krenak_trade)

        if krenak_trade is not None and profit_trade is not None:
            for f in _TRADE_FIELDS:
                a_val, e_val = getattr(krenak_trade, f), getattr(profit_trade, f)
                if a_val == e_val:
                    trade_diff.fields.append(FieldDiff(field=f, expected=e_val, actual=a_val))
                    continue
                delta = None
                within = False
                if f in _TIME_FIELDS and a_val is not None and e_val is not None:
                    delta = a_val - e_val
                    within = abs(delta) <= time_tolerance
                elif f in _PRICE_FIELDS and a_val is not None and e_val is not None:
                    delta = a_val - e_val
                    within = abs(delta) <= price_tolerance
                trade_diff.fields.append(
                    FieldDiff(field=f, expected=e_val, actual=a_val, delta=delta, within_tolerance=within)
                )

        report.trades.append(trade_diff)

    return report
