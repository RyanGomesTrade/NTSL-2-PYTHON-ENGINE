"""
Unit Tests for ProfitCSVConverter.

Covers every known Profit Pro CSV layout:
  - Semicolon separator (;), comma separator (,)
  - Portuguese header names (Abertura, Máxima, Mínima, Fechamento, Volume)
  - English header names (Open, High, Low, Close, Volume)
  - Brazilian number formats (vírgula decimal, ponto milhar)
  - Dot-decimal prices (174.830, standard)
  - Date+Time separate columns
  - Datetime unified column
  - Date-only column
  - OpenInterest column (optional)
  - Metadata lines at the top (Conta:, Titular:, etc.)
  - Large volumes and edge cases
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Callable
from unittest.mock import patch

import pandas as pd
import pytest

from engine.csv_converter import (
    ProfitCSVConverter,
    SchemaDetector,
    SchemaMapping,
    ValueParser,
    DateTimeUnifier,
    ColumnMapping,
    CSVConversionError,
    SchemaDetectionError,
)


# ============================================================================
# Fixtures: CSV strings in every major Profit Pro layout
# ============================================================================

# --- Layout 1: English headers, semicolon, separate date+time, Brazilian decimals ---
CSV_EN_SEMI_SEP = """Data;Hora;Abertura;Máxima;Mínima;Fechamento;Volume
02/01/2024;09:00:00;123,45;124,00;123,10;123,80;1000
02/01/2024;09:05:00;123,80;124,50;123,60;124,30;1500
02/01/2024;09:10:00;124,30;125,00;124,00;124,90;2000"""

# --- Layout 2: English headers, comma separator, datetime unified, dot prices ---
CSV_EN_COMMA_DATETIME = """Date,Open,High,Low,Close,Volume
2024-01-02 09:00:00,123.45,124.00,123.10,123.80,1000
2024-01-02 09:05:00,123.80,124.50,123.60,124.30,1500
2024-01-02 09:10:00,124.30,125.00,124.00,124.90,2000"""

# --- Layout 3: Portuguese headers, semicolon, date+time, Brazilian thousands ---
CSV_PT_LARGE = """Data;Hora;Abertura;Máxima;Mínima;Fechamento;Volume
02/01/2024;09:00:00;123,45;124,00;123,10;123,80;1.234
02/01/2024;09:05:00;123,80;124,50;123,60;124,30;1.567
02/01/2024;09:10:00;124,30;125,00;124,00;124,90;2.345.678"""

# --- Layout 4: Portuguese headers, semicolon, mixed thousands+decimals in volume ---
CSV_PT_VOL_BR = """Data;Hora;Abertura;Máxima;Mínima;Fechamento;Volume
02/01/2024;09:00:00;123,45;124,00;123,10;123,80;839.333.113,00
02/01/2024;09:05:00;123,80;124,50;123,60;124,30;1.567
02/01/2024;09:10:00;124,30;125,00;124,00;124,90;250"""

# --- Layout 5: Metadata lines + Portuguese headers ---
CSV_METADATA = """Conta: 123456
Titular: Teste
Data Inicial: 01/01/2024
Data Final: 02/01/2024
;Data;Hora;Abertura;Máxima;Mínima;Fechamento;Volume
;02/01/2024;09:00:00;123,45;124,00;123,10;123,80;1000
;02/01/2024;09:05:00;123,80;124,50;123,60;124,30;1500"""

# --- Layout 6: Date-only (no time), comma separator, dot prices ---
CSV_DATE_ONLY = """Date,Open,High,Low,Close,Volume
2024-01-02,123.45,124.00,123.10,123.80,1000
2024-01-03,124.30,125.00,124.00,124.90,2000
2024-01-04,124.90,125.50,124.50,125.10,1500"""

# --- Layout 7: English headers, semicolon, OpenInterest ---
CSV_WITH_OI = """Date;Time;Open;High;Low;Close;Volume;OpenInterest
2024-01-02;09:00:00;123.45;124.00;123.10;123.80;1000;50000
2024-01-02;09:05:00;123.80;124.50;123.60;124.30;1500;50100"""

# --- Layout 8: Single row (edge case) ---
CSV_SINGLE = """Date,Open,High,Low,Close,Volume
2024-01-02 09:00:00,123.45,124.00,123.10,123.80,1000"""

# --- Layout 9: Null/empty values ---
CSV_WITH_NULLS = """Date,Open,High,Low,Close,Volume
2024-01-02 09:00:00,123.45,124.00,,123.80,1000
2024-01-02 09:05:00,123.80,124.50,123.60,124.30,1500"""

# --- Layout 10: Latin-1 characters in header ---
CSV_LATIN_HEADER = """Data;Hora;Abertura;Máxima;Mínima;Último;Quantidade
02/01/2024;09:00:00;123,45;124,00;123,10;123,80;1000"""

# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def converter() -> ProfitCSVConverter:
    return ProfitCSVConverter(dayfirst=True)


@pytest.fixture
def schema_detector() -> SchemaDetector:
    return SchemaDetector()


@pytest.fixture
def value_parser() -> ValueParser:
    return ValueParser()


@pytest.fixture
def datetime_unifier() -> DateTimeUnifier:
    return DateTimeUnifier(dayfirst=True)


# ============================================================================
# SchemaDetector Tests
# ============================================================================

class TestSchemaDetector:
    """Schema detection from various CSV column sets."""

    def test_detect_english_semicolon(self, schema_detector: SchemaDetector):
        """English names: Abertura, Máxima, Mínima, Fechamento, Volume."""
        df = pd.read_csv(io.StringIO(CSV_EN_SEMI_SEP), sep=";")
        mapping = schema_detector.detect(df)
        targets = {m.target_name for m in mapping.mappings}
        assert {"Open", "High", "Low", "Close", "Volume"} <= targets
        assert mapping.has_separate_date_time
        assert mapping.has_datetime is False
        assert mapping.date_column is not None
        assert mapping.time_column is not None
        assert mapping.open_interest_column is None

    def test_detect_english_comma(self, schema_detector: SchemaDetector):
        """English names, comma, datetime column unified."""
        df = pd.read_csv(io.StringIO(CSV_EN_COMMA_DATETIME))
        mapping = schema_detector.detect(df)
        targets = {m.target_name for m in mapping.mappings}
        assert {"Open", "High", "Low", "Close", "Volume"} <= targets
        assert mapping.has_datetime
        assert mapping.has_separate_date_time is False

    def test_detect_portuguese(self, schema_detector: SchemaDetector):
        """Portuguese headers with semicolon."""
        df = pd.read_csv(io.StringIO(CSV_PT_LARGE), sep=";")
        mapping = schema_detector.detect(df)
        targets = {m.target_name for m in mapping.mappings}
        assert {"Open", "High", "Low", "Close", "Volume"} <= targets

    def test_detect_open_interest(self, schema_detector: SchemaDetector):
        """CSV with OpenInterest column."""
        df = pd.read_csv(io.StringIO(CSV_WITH_OI), sep=";")
        mapping = schema_detector.detect(df)
        assert mapping.open_interest_column is not None
        targets = {m.target_name for m in mapping.mappings}
        assert "OpenInterest" in targets

    def test_detect_date_only(self, schema_detector: SchemaDetector):
        """Date-only (no time column)."""
        df = pd.read_csv(io.StringIO(CSV_DATE_ONLY))
        mapping = schema_detector.detect(df)
        targets = {m.target_name for m in mapping.mappings}
        assert "Open" in targets
        # date column should be detected
    
    def test_detect_latin_header(self, schema_detector: SchemaDetector):
        """Portuguese with Último (accented)."""
        df = pd.read_csv(io.StringIO(CSV_LATIN_HEADER), sep=";")
        mapping = schema_detector.detect(df)
        targets = {m.target_name for m in mapping.mappings}
        assert "Close" in targets  # Último → Close
        assert "Volume" in targets  # Quantidade → Volume

    def test_detect_missing_required_raises(self, schema_detector: SchemaDetector):
        """Missing Close column should raise SchemaDetectionError."""
        bad_csv = "Data,Open,High,Low,Volume\n2024-01-02,1.0,2.0,0.5,100\n"
        df = pd.read_csv(io.StringIO(bad_csv))
        with pytest.raises(SchemaDetectionError, match="Close"):
            schema_detector.detect(df)

    def test_normalize_column_name(self, schema_detector: SchemaDetector):
        """Unicode normalization removes accents."""
        assert schema_detector._normalize_column_name("Fechamento") == "fechamento"
        assert schema_detector._normalize_column_name("Último") == "ultimo"
        assert schema_detector._normalize_column_name("Máxima") == "maxima"
        assert schema_detector._normalize_column_name(" Quantidade ") == "quantidade"


# ============================================================================
# ValueParser Tests
# ============================================================================

class TestValueParser:
    """Number parsing from Brazilian locale formats."""

    def test_parse_price_simple(self, value_parser: ValueParser):
        """Simple dot decimal (standard): 123.45 → 123.45."""
        assert value_parser.parse_price("123.45") == 123.45

    def test_parse_price_brazilian_comma(self, value_parser: ValueParser):
        """Comma decimal: 123,45 → 123.45."""
        assert value_parser.parse_price("123,45") == 123.45

    def test_parse_price_brazilian_mixed(self, value_parser: ValueParser):
        """Both comma and dot: 1.234,56 → 1234.56."""
        assert value_parser.parse_price("1.234,56") == 1234.56

    def test_parse_price_dot_three_decimals(self, value_parser: ValueParser):
        """Profit standard: 174.830 → 174.83 (dot as decimal, 3 places)."""
        assert value_parser.parse_price("174.830") == 174.83

    def test_parse_price_nan(self, value_parser: ValueParser):
        """NaN → None."""
        assert value_parser.parse_price(float("nan")) is None
        assert value_parser.parse_price(None) is None

    def test_parse_price_empty(self, value_parser: ValueParser):
        """Empty string → None."""
        assert value_parser.parse_price("") is None

    def test_parse_price_int(self, value_parser: ValueParser):
        """Integer as price: 100 → 100.0."""
        assert value_parser.parse_price("100") == 100.0

    def test_parse_volume_simple(self, value_parser: ValueParser):
        """Simple int: 1000 → 1000."""
        assert value_parser.parse_volume("1000") == 1000

    def test_parse_volume_with_thousands(self, value_parser: ValueParser):
        """Brazilian thousands: 1.234 → 1234."""
        assert value_parser.parse_volume("1.234") == 1234

    def test_parse_volume_full_brazilian(self, value_parser: ValueParser):
        """Full BR format: 839.333.113,00 → 839333113."""
        assert value_parser.parse_volume("839.333.113,00") == 839333113

    def test_parse_volume_with_decimal(self, value_parser: ValueParser):
        """BR format with decimal: 1.234,50 → 1234 (floor to int)."""
        assert value_parser.parse_volume("1.234,50") == 1234

    def test_parse_volume_nan(self, value_parser: ValueParser):
        """NaN → None."""
        assert value_parser.parse_volume(float("nan")) is None

    def test_volume_nulls_handled(self, value_parser: ValueParser):
        """None → None."""
        assert value_parser.parse_volume(None) is None

    def test_parse_open_interest_brazilian(self, value_parser: ValueParser):
        """Open interest in BR format: 500.000 → 500000.0."""
        val = value_parser.parse_open_interest("500.000")
        assert val == 500000.0

    def test_parse_open_interest_nan(self, value_parser: ValueParser):
        assert value_parser.parse_open_interest(float("nan")) is None


# ============================================================================
# DateTimeUnifier Tests
# ============================================================================

class TestDateTimeUnifier:
    """DateTime unification from various column layouts."""

    def test_unify_datetime_column(self, datetime_unifier: DateTimeUnifier):
        """datetime column already unified."""
        df = pd.DataFrame({"datetime_col": ["2024-01-02 09:00:00"]})
        mapping = SchemaMapping(
            mappings=[ColumnMapping("datetime_col", "datetime", "datetime")],
            has_datetime=True,
            datetime_column="datetime_col",
        )
        result = datetime_unifier.unify(df, mapping)
        assert isinstance(result.index, pd.DatetimeIndex)
        assert len(result) == 1
        assert result.index.name == "Date"

    def test_unify_date_time_separate(self, datetime_unifier: DateTimeUnifier):
        """date + time separate columns."""
        df = pd.DataFrame({
            "Data": ["02/01/2024"],
            "Hora": ["09:00:00"],
        })
        mapping = SchemaMapping(
            mappings=[
                ColumnMapping("Data", "date", "date"),
                ColumnMapping("Hora", "time", "time"),
            ],
            has_separate_date_time=True,
            date_column="Data",
            time_column="Hora",
        )
        result = datetime_unifier.unify(df, mapping)
        assert isinstance(result.index, pd.DatetimeIndex)
        assert result.index[0] == pd.Timestamp("2024-01-02 09:00:00")

    def test_unify_date_only(self, datetime_unifier: DateTimeUnifier):
        """Only date column."""
        df = pd.DataFrame({"Data": ["02/01/2024"]})
        mapping = SchemaMapping(
            mappings=[ColumnMapping("Data", "date", "date")],
            date_column="Data",
        )
        result = datetime_unifier.unify(df, mapping)
        assert isinstance(result.index, pd.DatetimeIndex)
        assert result.index[0].hour == 0  # midnight default

    def test_unify_drops_invalid_dates(self, datetime_unifier: DateTimeUnifier):
        """Rows with invalid dates are dropped."""
        df = pd.DataFrame({"dt": ["2024-01-02", "not_a_date", "2024-01-03"]})
        mapping = SchemaMapping(
            mappings=[ColumnMapping("dt", "datetime", "datetime")],
            has_datetime=True,
            datetime_column="dt",
        )
        result = datetime_unifier.unify(df, mapping)
        assert len(result) == 2  # "not_a_date" dropped

    def test_unify_sorts_chronological(self, datetime_unifier: DateTimeUnifier):
        """Result is sorted ascending, even if input is random."""
        import numpy as np
        dates = ["2024-01-05", "2024-01-03", "2024-01-10", "2024-01-01"]
        df = pd.DataFrame({"dt": dates})
        mapping = SchemaMapping(
            mappings=[ColumnMapping("dt", "datetime", "datetime")],
            has_datetime=True,
            datetime_column="dt",
        )
        result = datetime_unifier.unify(df, mapping)
        assert result.index.is_monotonic_increasing


# ============================================================================
# Full Pipeline Integration Tests
# ============================================================================

class TestProfitCSVConverter:
    """End-to-end conversion from CSV string to backtesting.py DataFrame."""

    def test_convert_en_semicolon_pipeline(self, converter: ProfitCSVConverter):
        """English headers, semicolons, separate date+time, BR decimals."""
        df = converter.convert_text(CSV_EN_SEMI_SEP, "test-en-semi")
        self._assert_backtest_ready(df, expected_rows=3)

    def test_convert_en_comma_pipeline(self, converter: ProfitCSVConverter):
        """English headers, commas, datetime unified, dot prices."""
        df = converter.convert_text(CSV_EN_COMMA_DATETIME, "test-en-comma")
        self._assert_backtest_ready(df, expected_rows=3)

    def test_convert_portuguese_pipeline(self, converter: ProfitCSVConverter):
        """Portuguese headers, semicolons, BR thousands volumes."""
        df = converter.convert_text(CSV_PT_LARGE, "test-pt")
        self._assert_backtest_ready(df, expected_rows=3)
        # Volume should be parsed correctly
        assert df["Volume"].iloc[2] == 2345678  # 2.345.678
        assert df["Volume"].iloc[1] == 1567      # 1.567
        assert df["Volume"].iloc[0] == 1234      # 1.234

    def test_convert_brazilian_volume_full(self, converter: ProfitCSVConverter):
        """Complete BR volume: 839.333.113,00."""
        df = converter.convert_text(CSV_PT_VOL_BR, "test-vol-br")
        self._assert_backtest_ready(df, expected_rows=3)
        # 839.333.113,00 → 839333113
        assert df["Volume"].iloc[0] == 839333113
        assert df["Volume"].iloc[2] == 250  # simple int

    def test_convert_with_metadata(self, converter: ProfitCSVConverter):
        """Metadata lines at the top should be auto-skipped."""
        df = converter.convert_text(CSV_METADATA, "test-meta")
        self._assert_backtest_ready(df, expected_rows=2)

    def test_convert_date_only(self, converter: ProfitCSVConverter):
        """Date-only (no time) should work with midnight default."""
        df = converter.convert_text(CSV_DATE_ONLY, "test-date-only")
        self._assert_backtest_ready(df, expected_rows=3)
        # All timestamps should be midnight
        assert all(ts.hour == 0 for ts in df.index)

    def test_convert_with_open_interest(self, converter: ProfitCSVConverter):
        """OpenInterest column should be preserved."""
        df = converter.convert_text(CSV_WITH_OI, "test-oi")
        self._assert_backtest_ready(df, expected_rows=2)
        assert "OpenInterest" in df.columns
        assert df["OpenInterest"].iloc[0] == 50000.0

    def test_convert_single_row(self, converter: ProfitCSVConverter):
        """Single row should work."""
        df = converter.convert_text(CSV_SINGLE, "test-single")
        self._assert_backtest_ready(df, expected_rows=1)

    def test_convert_drops_nulls(self, converter: ProfitCSVConverter):
        """Rows with NaN in OHLC should be dropped."""
        df = converter.convert_text(CSV_WITH_NULLS, "test-nulls")
        self._assert_backtest_ready(df, expected_rows=1)  # only valid row

    def test_convert_latin_header(self, converter: ProfitCSVConverter):
        """Portuguese with accented Último and Quantidade."""
        df = converter.convert_text(CSV_LATIN_HEADER, "test-latin")
        self._assert_backtest_ready(df, expected_rows=1)

    def test_convert_preserves_types(self, converter: ProfitCSVConverter):
        """All OHLCV columns must have correct types."""
        df = converter.convert_text(CSV_EN_COMMA_DATETIME)
        assert df["Open"].dtype == float
        assert df["High"].dtype == float
        assert df["Low"].dtype == float
        assert df["Close"].dtype == float
        assert df["Volume"].dtype == int or df["Volume"].dtype == float

    def test_convert_empty_csv_raises(self, converter: ProfitCSVConverter):
        """Empty CSV should raise."""
        with pytest.raises(CSVConversionError):
            converter.convert_text("", "empty")

    def test_convert_missing_columns_raises(self, converter: ProfitCSVConverter):
        """Missing OHLC columns should raise."""
        bad = "Data,Random,Cols\n01/01/2024,1.0,2.0\n"
        with pytest.raises(CSVConversionError):
            converter.convert_text(bad, "bad-cols")

    def test_convert_file_integration(self, tmp_path: Path, converter: ProfitCSVConverter):
        """Convert from file path (save temp CSV first)."""
        csv_path = tmp_path / "test.csv"
        csv_path.write_text(CSV_EN_COMMA_DATETIME, encoding="utf-8")
        df = converter.convert_file(csv_path)
        self._assert_backtest_ready(df, expected_rows=3)

    def _assert_backtest_ready(self, df: pd.DataFrame, expected_rows: int):
        """Assert DataFrame is ready for backtesting.Backtest.__init__."""
        assert isinstance(df.index, pd.DatetimeIndex), f"Expected DatetimeIndex, got {type(df.index)}"
        assert df.index.name == "Date", f"Expected index name 'Date', got '{df.index.name}'"
        required = {"Open", "High", "Low", "Close", "Volume"}
        missing = required - set(df.columns)
        assert not missing, f"Missing columns: {missing}"
        assert len(df) == expected_rows, f"Expected {expected_rows} rows, got {len(df)}"
        assert df.index.is_monotonic_increasing, "Index must be sorted ascending"
        assert not df[["Open", "High", "Low", "Close"]].isnull().values.any(), "NaN in OHLC"


class TestCLI:
    """CLI interface smoke tests."""

    def test_cli_help(self):
        """Running --help does not crash."""
        import subprocess, sys
        result = subprocess.run(
            [sys.executable, "-m", "engine.csv_converter", "--help"],
            capture_output=True, text=True
        )
        assert result.returncode == 0
        assert "Conversor CSV Profit Pro" in result.stdout

    def test_cli_dry_run(self, tmp_path: Path):
        """CLI dry-run mode processes without writing."""
        csv_path = tmp_path / "test.csv"
        csv_path.write_text(CSV_EN_COMMA_DATETIME, encoding="utf-8")

        import subprocess, sys
        result = subprocess.run(
            [sys.executable, "-m", "engine.csv_converter", str(csv_path), "--dry-run"],
            capture_output=True, text=True
        )
        assert result.returncode == 0
        assert "DRY-RUN" in result.stdout

class TestISODatesIgnoreDayfirst:
    """Rodada 46: `dayfirst` was applied to every date string, including
    ISO-8601 ones that state their own field order.

    pandas honours dayfirst regardless, so "2026-08-03" was read as
    8 March 2026 - month and day swapped. The swap is consistent across
    the file, so the series still sorts correctly and nothing downstream
    looks broken; only the dates themselves are wrong.

    Found while validating against a real WINQ26 export: four
    consecutive sessions (03-06/08/2026) came back as 08/03, 08/04,
    08/05 and 08/06 of 2026 - four dates a month apart instead of four
    consecutive days. That is precisely the input every session rule
    consumes: DAY-order expiry at session boundaries, per-day grouping
    in reports, walk-forward window edges, the timestamps in the trades
    table.
    """

    ISO = (
        "datetime,Open,High,Low,Close,Volume\n"
        "2026-08-03 09:03:00,179590,179590,179115,179200,100\n"
        "2026-08-04 09:03:00,178000,178100,177900,178050,100\n"
    )
    BR = (
        "datetime,Open,High,Low,Close,Volume\n"
        "03/08/2026 09:03:00,179590,179590,179115,179200,100\n"
        "04/08/2026 09:03:00,178000,178100,177900,178050,100\n"
    )

    def test_iso_dates_are_not_reinterpreted(self):
        df = ProfitCSVConverter(dayfirst=True).convert_text(self.ISO, "iso.csv")
        assert [d.strftime("%Y-%m-%d") for d in df.index] == ["2026-08-03", "2026-08-04"]

    def test_brazilian_dates_still_honour_dayfirst(self):
        """The fix must not cost the setting its actual job."""
        df = ProfitCSVConverter(dayfirst=True).convert_text(self.BR, "br.csv")
        assert [d.strftime("%Y-%m-%d") for d in df.index] == ["2026-08-03", "2026-08-04"]

    def test_iso_and_brazilian_agree(self):
        a = ProfitCSVConverter(dayfirst=True).convert_text(self.ISO, "iso.csv")
        b = ProfitCSVConverter(dayfirst=True).convert_text(self.BR, "br.csv")
        assert list(a.index) == list(b.index)

    def test_consecutive_sessions_stay_consecutive(self):
        """The symptom that made this visible: consecutive trading days
        must not land a month apart."""
        df = ProfitCSVConverter(dayfirst=True).convert_text(self.ISO, "iso.csv")
        gap = (df.index[1] - df.index[0]).days
        assert gap == 1, f"dias consecutivos viraram {gap} dias de distancia"
