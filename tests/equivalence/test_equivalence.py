"""South Krenak <-> Profit Pro equivalence suite.

Runs each case under tests/equivalence/cases/ through the real South Krenak
compile+runtime pipeline (see harness.py) and checks two independent
things:

1. The script actually compiles and runs to completion (a real
   regression signal on its own, whether or not a Profit reference
   exists).
2. Whenever a case ships a real Profit Pro export
   (profit_trades.csv/profit_summary.json), the run is diffed against it
   trade-by-trade and the first divergence is reported. No case currently
   has one - see the development history - so this test is skipped (not passed)
   until real exports are added, to avoid reporting false confidence.

Case-specific invariant tests (test_<case>_invariants) encode what MUST
be true about a case's own arithmetic regardless of what the real
platform reports (e.g. Buy & Hold can only ever produce one trade whose
P&L is exactly (final close - entry price) * quantity) - these give real
protection today, before any Profit data exists.
"""
import json
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from tests.equivalence import harness

CASES_DIR = Path(__file__).resolve().parent / "cases"


def _discover_cases():
    if not CASES_DIR.exists():
        return []
    return sorted(
        p for p in CASES_DIR.iterdir()
        if p.is_dir() and (p / "strategy.ntsl").exists()
    )


CASE_DIRS = _discover_cases()
CASE_IDS = [p.name for p in CASE_DIRS]


def _load_case(case_dir: Path):
    config = json.loads((case_dir / "config.json").read_text(encoding="utf-8"))
    source = (case_dir / "strategy.ntsl").read_text(encoding="utf-8")
    candles = harness.load_candles(
        case_dir / config["candles_file"], config["symbol"], config.get("timeframe", "M1"),
    )
    return config, source, candles


# Several cases run thousands of bars through indicators that recompute
# their full history on every call (see the development history's O(n^3) MACD
# finding) - a single run can take well over a minute. Both the
# parametrized `case` fixture AND the per-case invariant tests need the
# same run, so this cache (keyed by case_dir) makes sure each case is
# only ever executed ONCE per test session, not once per test function.
_RUN_CACHE: dict = {}


def _run_case(case_dir: Path):
    cached = _RUN_CACHE.get(case_dir)
    if cached is not None:
        return cached
    config, source, candles = _load_case(case_dir)
    result = harness.run_strategy(
        source, candles,
        initial_capital=Decimal(str(config["initial_capital"])),
        default_quantity=Decimal(str(config["default_quantity"])),
        # Optional per-case "Zerar Posicao" (manual NTSL (Nelogica)
        # ~line 1446) - defaults to off, matching every case that
        # doesn't set it, unchanged from before Round 20.
        flatten_at_session_end=bool(config.get("flatten_at_session_end", False)),
        session_end_time=int(config.get("session_end_time", 1758)),
    )

    # Optional warm-up prefix (Round 21 - see the development history's EMA
    # cold-start finding). The runtime always sees the FULL candle
    # series above (warm-up + comparison window) so indicators are
    # genuinely seeded from real prior history; warmup_bars is a pure
    # documentation/sanity field asserting candles.csv's prefix wasn't
    # silently edited out of sync with comparison_start.
    warmup_bars = config.get("warmup_bars")
    comparison_start_raw = config.get("comparison_start")
    if warmup_bars is not None and comparison_start_raw is not None:
        comparison_start = datetime.fromisoformat(comparison_start_raw)
        actual_prefix = sum(1 for c in candles if c.timestamp < comparison_start)
        assert actual_prefix == warmup_bars, (
            f"{case_dir.name}: config.json's warmup_bars ({warmup_bars}) doesn't match "
            f"the actual number of candles before comparison_start ({actual_prefix}) - "
            f"candles.csv and config.json are out of sync."
        )

    _RUN_CACHE[case_dir] = (config, candles, result)
    return config, candles, result


@pytest.fixture(params=CASE_DIRS, ids=CASE_IDS)
def case(request):
    case_dir = request.param
    config, candles, result = _run_case(case_dir)
    return case_dir, config, candles, result


def test_strategy_compiles_and_runs(case):
    case_dir, config, candles, result = case
    assert len(result.equity_curve) == len(candles), (
        f"{case_dir.name}: equity curve length ({len(result.equity_curve)}) "
        f"!= candle count ({len(candles)}) - the run didn't process every bar."
    )


def test_against_profit_reference(case):
    case_dir, config, candles, result = case
    reference = harness.load_profit_reference(case_dir)
    if reference is None:
        pytest.skip(
            f"Sem gabarito real do Profit Pro ainda para '{case_dir.name}' "
            f"- aguardando profit_trades.csv (ver the development history)."
        )

    # Generic warm-up / comparison-window mechanism (Round 21): a case
    # may prepend real prior-history bars to candles.csv purely to seed
    # indicators (config.json's warmup_bars/comparison_start), in which
    # case only trades that opened at/after comparison_start count as
    # "official" - a warm-up-period trade is never in the Profit export
    # to begin with. No case-specific code needed here or in any case
    # folder - it's driven entirely by config.json.
    comparison_start = config.get("comparison_start")
    comparison_end = config.get("comparison_end")
    windowed_result = harness.filter_comparison_window(
        result,
        datetime.fromisoformat(comparison_start) if comparison_start else None,
        datetime.fromisoformat(comparison_end) if comparison_end else None,
    )

    tol = config.get("comparison_tolerance") or {}
    report = harness.compare(
        case_dir.name, windowed_result, reference,
        time_tolerance=timedelta(seconds=tol.get("seconds", 0)),
        price_tolerance=Decimal(str(tol.get("points", 0))),
    )
    # report.format_full() always lists EVERY trade/field (exact, within
    # tolerance, or divergent) - tolerance only classifies a difference,
    # it never hides it from this output.
    assert report.ok, report.format_full()


# ---------------------------------------------------------------------------
# Case-specific invariants (South Krenak-only correctness, no Profit data needed)
# ---------------------------------------------------------------------------

def test_buy_and_hold_invariants():
    case_dir = CASES_DIR / "01_buy_and_hold"
    config, candles, result = _run_case(case_dir)

    assert len(result.trades) == 1, "Buy & Hold so pode gerar exatamente 1 trade."
    trade = result.trades[0]
    assert trade.direction == "compra"
    # Round 20: market orders fill on the NEXT bar's Open, not the same
    # bar's Close - the signal (bar 0, "if not HasPosition") can only be
    # known once bar 0 closes, so the earliest a market order can reach
    # the market is bar 1 (manual NTSL (Nelogica) ~line 1368; confirmed
    # against a real Profit Pro trade log - see PendingOrder's docstring).
    assert trade.entry_time == candles[1].timestamp
    assert trade.entry_price == candles[1].open, (
        "BuyAtMarket decidido na barra 0 deve preencher no Open da barra 1 "
        "(a primeira barra em que a ordem podia ter chegado ao mercado)."
    )
    assert trade.exit_time is None, "A posicao nunca e fechada neste caso - deve seguir aberta ate o fim."
    expected_pnl = (candles[-1].close - trade.entry_price) * trade.quantity
    assert trade.pnl == expected_pnl, (
        f"P&L de Buy & Hold e pura aritmetica: esperado {expected_pnl}, South Krenak deu {trade.pnl}."
    )
    assert result.final_equity == config["initial_capital"] + expected_pnl


def test_sell_and_hold_invariants():
    case_dir = CASES_DIR / "02_sell_and_hold"
    config, candles, result = _run_case(case_dir)

    assert len(result.trades) == 1, (
        "SellShortAtMarket na barra 0 + BuyToCoverAtMarket na barra fixa, "
        "com guarda contra reentrada, so pode gerar exatamente 1 trade fechada."
    )
    trade = result.trades[0]
    assert trade.direction == "venda"
    # Round 20: both the entry (decided on bar 0) and the exit (decided
    # when CurrentBar=5368) are market orders - each fills on the NEXT
    # bar's Open, one bar later than the signal that triggered it.
    assert trade.entry_time == candles[1].timestamp
    assert trade.entry_price == candles[1].open
    exit_signal_bar = 5368
    assert trade.exit_time == candles[exit_signal_bar + 1].timestamp
    assert trade.exit_price == candles[exit_signal_bar + 1].open
    expected_pnl = trade.entry_price - trade.exit_price  # short: lucro = entrada - saida
    assert trade.pnl == expected_pnl, (
        f"P&L de uma venda a descoberto fechada e pura aritmetica (entrada-saida): "
        f"esperado {expected_pnl}, South Krenak deu {trade.pnl}."
    )
    assert result.final_equity == config["initial_capital"] + expected_pnl


def test_ema_cross_invariants():
    """Independently re-validated (see session notes) against a Python
    reference EMA over the FULL 10737-bar dataset: all 486 crossover
    bars produced by an independent walk-forward EMA(9)/EMA(21)
    recomputation match South Krenak's own trade SIGNAL bars exactly (that
    validation predates the Round 20 next-bar-fill fix, so it checked
    signal timing, not fill timing - fill timing is covered generically
    by _assert_reversal_trade_mechanics below). That expensive double-
    computation isn't repeated on every test run (each MediaExp call
    recomputes its full history - O(n) per call, O(n^2) over a whole
    backtest - a real performance characteristic worth optimizing
    separately, not a correctness bug); instead this checks cheaper
    structural invariants that must hold given that mechanism is
    correct."""
    case_dir = CASES_DIR / "03_ema_cross"
    config, candles, result = _run_case(case_dir)
    opens_by_time = {c.timestamp: c.open for c in candles}

    assert len(result.trades) > 0, "a serie sintetica deve produzir varios cruzamentos de EMA 9x21."
    _assert_reversal_trade_mechanics(result, opens_by_time)


def _assert_reversal_trade_mechanics(result, opens_by_time):
    """Shared structural checks for the reversal-style cases (EMA cross,
    RSI, MACD, ...): trades never overlap, fill at the NEXT bar's Open
    after the signal bar (Round 20 - see PendingOrder's docstring in
    engine/ntsl/runtime.py), and closed-trade P&L is exact arithmetic.
    RSI's own formula was independently validated against pandas in an
    earlier round (exact match) and the reversal state machine was
    proven against an independent EMA-crossover reference in
    test_ema_cross_invariants - this checks the same mechanical
    guarantees without repeating either expensive derivation.

    NOTE (Round 20 post-mortem): this used to also assert trades always
    alternate direction. That was only ever true by coincidence of the
    OLD same-bar-fill model, where an exit and its reversal entry were
    queued and filled atomically together. Scripts that gate re-entry
    with `if not HasPosition then ...` (04_rsi, 05_bollinger, 06_macd,
    08_donchian_breakout) re-read HasPosition on the fill bar, one bar
    after the exit was queued - by then the indicator condition may
    have already changed and the guard may simply not fire, leaving the
    position flat until an unrelated LATER signal opens the same
    direction again (e.g. RSI case, trades 33->34: a long exits at
    10:31 because IFR>70, IFR drops back under 70 before the guard can
    re-fire a short, then IFR<30 opens a fresh long at 11:35 - two
    legitimate, non-overlapping 'compra' trades with a flat gap between
    them, not a runtime bug). Scripts with an UNGUARDED reversal entry
    (03_ema_cross, and 07_atr_stop's single-shot exit) queue the cover
    and the new entry in the same bar, so they still always alternate -
    that's a property of the script's own logic, not a runtime
    guarantee, so it's not asserted here generically."""
    prev_exit_time = None
    for i, t in enumerate(result.trades, start=1):
        if prev_exit_time is not None:
            assert t.entry_time >= prev_exit_time, (
                f"Trade {i}: entrada antes da saida da trade anterior - posicoes sobrepostas."
            )
        prev_exit_time = t.exit_time
        assert t.entry_price == opens_by_time[t.entry_time], (
            f"Trade {i}: ordem a mercado deve preencher no Open da barra seguinte ao sinal."
        )
        if t.exit_time is not None:
            assert t.exit_price == opens_by_time[t.exit_time]
            expected_pnl = (
                (t.exit_price - t.entry_price) if t.direction == "compra"
                else (t.entry_price - t.exit_price)
            ) * t.quantity
            assert t.pnl == expected_pnl, f"Trade {i}: P&L nao bate com (saida-entrada)*qtd."
    closed_pnl = sum((t.pnl for t in result.trades if t.exit_time is not None), Decimal("0"))
    open_pnl = sum((t.pnl for t in result.trades if t.exit_time is None), Decimal("0"))
    assert result.net_profit == closed_pnl + open_pnl


def test_rsi_invariants():
    case_dir = CASES_DIR / "04_rsi"
    config, candles, result = _run_case(case_dir)
    opens_by_time = {c.timestamp: c.open for c in candles}

    assert len(result.trades) > 0, "a serie sintetica deve cruzar os limiares 30/70 do IFR(14) varias vezes."
    _assert_reversal_trade_mechanics(result, opens_by_time)


def test_bollinger_invariants():
    case_dir = CASES_DIR / "05_bollinger"
    config, candles, result = _run_case(case_dir)
    opens_by_time = {c.timestamp: c.open for c in candles}

    assert len(result.trades) > 0, "a serie sintetica deve tocar as bandas de Bollinger varias vezes."
    _assert_reversal_trade_mechanics(result, opens_by_time)


def test_macd_invariants():
    """Uses a reduced 200-bar dataset - see cases/06_macd/config.json's
    note_dataset_reduzido for the O(n^3) performance finding that forced
    this (MACD's own history-rebuilding loop, not a correctness issue)."""
    case_dir = CASES_DIR / "06_macd"
    config, candles, result = _run_case(case_dir)
    opens_by_time = {c.timestamp: c.open for c in candles}

    assert len(result.trades) > 0, "200 barras devem produzir varios cruzamentos MACD/Sinal."
    _assert_reversal_trade_mechanics(result, opens_by_time)


def test_atr_stop_invariants():
    case_dir = CASES_DIR / "07_atr_stop"
    config, candles, result = _run_case(case_dir)

    assert len(result.trades) == 1, "Compra unica + saida unica por stop - so pode gerar 1 trade fechada."
    trade = result.trades[0]
    assert trade.direction == "compra"
    assert trade.entry_time == candles[1].timestamp
    assert trade.entry_price == candles[1].open
    assert trade.exit_time is not None, "O stop deve ter disparado dentro do periodo."
    exit_idx = next(i for i, c in enumerate(candles) if c.timestamp == trade.exit_time)
    assert trade.exit_price == candles[exit_idx].open, (
        "SellAtMarket decidido quando o stop dispara so preenche na barra seguinte."
    )
    expected_pnl = (trade.exit_price - trade.entry_price) * trade.quantity
    assert trade.pnl == expected_pnl


def test_donchian_breakout_invariants():
    case_dir = CASES_DIR / "08_donchian_breakout"
    config, candles, result = _run_case(case_dir)
    opens_by_time = {c.timestamp: c.open for c in candles}

    assert len(result.trades) > 0, "a serie sintetica deve romper o canal de Donchian(20) varias vezes."
    _assert_reversal_trade_mechanics(result, opens_by_time)


def test_limit_order_invariants():
    """This case exists specifically to validate real Limit order fill
    semantics: BuyLimit must rest UNFILLED until the market actually
    trades at or through the limit price - not fill instantly at
    whatever price was requested. A real bug of exactly that shape
    (BuyLimit(100000,1) filling immediately with the market at 194000)
    was found and fixed while building this case - see PendingOrder's
    docstring in engine/ntsl/runtime.py. The Limit entry's own timing
    was already correct before Round 20 (conditional fill, checked from
    the bar after it was placed onward) - only the market-order EXIT
    shifted by one more bar in that round."""
    case_dir = CASES_DIR / "09_limit_orders"
    config, candles, result = _run_case(case_dir)

    assert len(result.trades) == 1
    trade = result.trades[0]
    limit_price = candles[0].close - 200

    # The order must NOT have filled on bar 0 (or any earlier bar) at the
    # requested limit price before the market actually traded there.
    entry_idx = next(i for i, c in enumerate(candles) if c.timestamp == trade.entry_time)
    assert entry_idx > 0, "BuyLimit nao pode preencher na propria barra em que foi colocada sem o mercado ter alcancado o preco."
    for c in candles[:entry_idx]:
        assert c.low > limit_price, (
            f"Barra {c.timestamp} teve Low={c.low} <= limite {limit_price} mas a ordem so encheu depois "
            f"({trade.entry_time}) - inconsistente."
        )
    assert candles[entry_idx].low <= limit_price, "A barra de preenchimento deve realmente ter alcancado o preco limite."
    assert trade.entry_price == limit_price, "Preenchimento deve ser exatamente no preco limite (o Open dessa barra nao gapeou atraves dele)."

    assert trade.exit_time is not None
    exit_idx = next(i for i, c in enumerate(candles) if c.timestamp == trade.exit_time)
    assert trade.exit_price == candles[exit_idx].open, (
        "SellAtMarket decidido assim que a posicao abre so preenche na barra seguinte."
    )
    expected_pnl = (trade.exit_price - trade.entry_price) * trade.quantity
    assert trade.pnl == expected_pnl


def test_stop_take_profit_invariants():
    """Validates the bracket (SellShortStop + SellShortLimit resting
    simultaneously, one cancelling the other) closes the long exactly
    once, at whichever level the market reached first, with no stray
    fill from the order CancelPendingOrders should have removed. The
    Stop/Limit exit's own timing is unaffected by Round 20 (it was
    already conditional-fill, checked from the bar after it was placed
    onward) - only the market-order ENTRY shifted by one bar."""
    case_dir = CASES_DIR / "10_stop_take_profit"
    config, candles, result = _run_case(case_dir)

    assert len(result.fills) == 2, (
        f"Deveria haver exatamente 2 fills (entrada + saida por stop OU alvo, nunca ambos): "
        f"{len(result.fills)} encontrados."
    )
    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade.direction == "compra"
    assert trade.entry_time == candles[1].timestamp
    assert trade.entry_price == candles[1].open
    assert trade.exit_time is not None

    stop_level = trade.entry_price - 150
    target_level = trade.entry_price + 300
    exit_idx = next(i for i, c in enumerate(candles) if c.timestamp == trade.exit_time)

    hit_stop = candles[exit_idx].low <= stop_level
    hit_target = candles[exit_idx].high >= target_level
    assert hit_stop or hit_target, "A barra de saida deve realmente ter tocado o stop ou o alvo."

    if trade.exit_price == target_level:
        assert hit_target
        for c in candles[:exit_idx]:
            assert c.high < target_level and c.low > stop_level, (
                "Nem o stop nem o alvo podiam ter sido tocados antes da barra de saida reportada."
            )
    else:
        assert trade.exit_price == stop_level
        assert hit_stop
        for c in candles[:exit_idx]:
            assert c.high < target_level and c.low > stop_level

    expected_pnl = (trade.exit_price - trade.entry_price) * trade.quantity
    assert trade.pnl == expected_pnl
