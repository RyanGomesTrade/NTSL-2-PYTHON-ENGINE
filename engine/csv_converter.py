"""
Módulo Conversor CSV Profit Pro → backtesting.py

Este módulo implementa a conversão robusta de arquivos CSV exportados pelo
Profit Pro (Nelogica) para o formato esperado pelo backtesting.py.

Arquitetura:
    CSV Bruto (Profit Pro)
          ↓
    CSVLoader (detecção encoding/separador/metadados)
          ↓
    SchemaDetector (mapeamento colunas Profit → padrão)
          ↓
    ValueParser (conversão numéricos brasileiros → float/int)
          ↓
    DateTimeUnifier (combina data/hora, formata para DatetimeIndex)
          ↓
    DataFrame com Open, High, Low, Close e Volume, indexado por data

Formato de saída (colunas obrigatórias):
    Date        → datetime (índice DatetimeIndex)
    Open        → float
    High        → float
    Low         → float
    Close       → float
    Volume      → int
    OpenInterest → float (opcional)

Exemplo de uso:
    converter = ProfitCSVConverter()
    df = converter.convert("caminho/arquivo.csv")
    # df.index é DatetimeIndex, colunas: Open, High, Low, Close, Volume
    bt = Backtest(df, MinhaEstrategia, cash=100_000)
"""

from __future__ import annotations

import io
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from engine.csv_loader import CSVLoader, CSVLoadError, CSVDetectionError

logger = logging.getLogger(__name__)


# ============================================================================
# Tipos e Estruturas de Dados
# ============================================================================

@dataclass
class ColumnMapping:
    """
    Mapeamento de uma coluna do CSV Profit para o padrão backtesting.py.
    
    Attributes:
        source_name: Nome original da coluna no CSV
        target_name: Nome padrão backtesting.py (Open, High, Low, Close, Volume, Date, Time, OpenInterest)
        parser_type: Tipo de parser a aplicar ('price', 'volume', 'datetime', 'date', 'time', 'open_interest')
    """
    source_name: str
    target_name: str
    parser_type: str


@dataclass
class SchemaMapping:
    """
    Mapeamento completo do schema detectado.
    
    Attributes:
        mappings: Lista de ColumnMapping detectados
        has_datetime: Se existe coluna datetime unificada
        has_separate_date_time: Se data e hora estão em colunas separadas
        date_column: Nome da coluna de data (se separada)
        time_column: Nome da coluna de hora (se separada)
        datetime_column: Nome da coluna datetime (se unificada)
        volume_column: Nome da coluna de volume
        open_interest_column: Nome da coluna de open interest (opcional)
        price_columns: Lista de colunas de preço (Open, High, Low, Close)
    """
    mappings: list[ColumnMapping] = field(default_factory=list)
    has_datetime: bool = False
    has_separate_date_time: bool = False
    date_column: Optional[str] = None
    time_column: Optional[str] = None
    datetime_column: Optional[str] = None
    volume_column: Optional[str] = None
    open_interest_column: Optional[str] = None
    price_columns: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Retorna dict com mapeamento source -> target para rename do DataFrame."""
        return {m.source_name: m.target_name for m in self.mappings}


# ============================================================================
# Exceções
# ============================================================================

class CSVConversionError(Exception):
    """Erro durante conversão de CSV Profit para formato backtesting.py."""
    pass


class SchemaDetectionError(CSVConversionError):
    """Erro na detecção de schema/colunas do CSV."""
    pass


class ValueParsingError(CSVConversionError):
    """Erro ao converter valores numéricos."""
    pass


# ============================================================================
# Detector de Schema
# ============================================================================

class SchemaDetector:
    """
    Detecta automaticamente o schema de um CSV do Profit Pro.
    
    Responsabilidades:
    - Identificar colunas OHLCV por nome (com/sem acentos, português/inglês)
    - Detectar se data/hora estão unificadas ou separadas
    - Identificar coluna de OpenInterest (opcional)
    - Retornar SchemaMapping para conversão posterior
    """
    
    # Mapeamento normalizado (sem acentos, lowercase) -> target padrão
    COLUMN_ALIASES = {
        # Preços
        "open": "Open", "abertura": "Open", "aber": "Open", "o": "Open",
        "high": "High", "maxima": "High", "maximo": "High", "max": "High", "h": "High",
        "low": "Low", "minima": "Low", "minimo": "Low", "min": "Low", "l": "Low",
        "close": "Close", "fechamento": "Close", "ultimo": "Close", "ult": "Close", "c": "Close",
        # Volume
        "volume": "Volume", "vol": "Volume", "v": "Volume", "quantidade": "Volume", "qtd": "Volume",
        # Data/hora
        "datetime": "datetime", "data_hora": "datetime", "date_time": "datetime", "dt": "datetime",
        "date": "date", "data": "date", "d": "date",
        "time": "time", "hora": "time", "h": "time",
        # Open Interest
        "openinterest": "OpenInterest", "open_interest": "OpenInterest", 
        "interesse_aberto": "OpenInterest", "oi": "OpenInterest",
    }
    
    # Tipos de parser por target
    PARSER_TYPES = {
        "Open": "price", "High": "price", "Low": "price", "Close": "price",
        "Volume": "volume",
        "datetime": "datetime", "date": "date", "time": "time",
        "OpenInterest": "open_interest",
    }
    
    def __init__(self):
        self.logger = logging.getLogger(f"{__name__}.SchemaDetector")
    
    @staticmethod
    def _normalize_column_name(name: str) -> str:
        """Normaliza nome da coluna: remove acentos, lowercase, trim."""
        if not isinstance(name, str):
            name = str(name)
        name = name.strip().lower()
        # Remove acentos
        return "".join(
            c for c in unicodedata.normalize("NFD", name) 
            if not unicodedata.combining(c)
        )
    
    def detect(self, df: pd.DataFrame) -> SchemaMapping:
        """
        Detecta schema do DataFrame carregado.
        
        Args:
            df: DataFrame bruto do CSV (após CSVLoader)
            
        Returns:
            SchemaMapping com mapeamentos detectados
            
        Raises:
            SchemaDetectionError: Se não encontrar colunas obrigatórias OHLC
        """
        mappings = []
        seen_targets = set()
        
        self.logger.debug(f"Colunas detectadas no CSV: {list(df.columns)}")
        
        for col in df.columns:
            normalized = self._normalize_column_name(col)
            target = self.COLUMN_ALIASES.get(normalized)
            
            if target and target not in seen_targets:
                parser_type = self.PARSER_TYPES.get(target, "unknown")
                mappings.append(ColumnMapping(
                    source_name=col,
                    target_name=target,
                    parser_type=parser_type
                ))
                seen_targets.add(target)
                self.logger.debug(f"Mapeado: '{col}' -> '{target}' (parser: {parser_type})")
            else:
                self.logger.debug(f"Coluna ignorada (não reconhecida ou duplicada): '{col}'")
        
        # Analisa estrutura de data/hora - use TARGET names since rename happens after
        targets = {m.target_name for m in mappings}
        has_datetime = "datetime" in targets
        has_date = "date" in targets
        has_time = "time" in targets
        
        # Promotion: if 'date' column exists but no 'datetime', check if date values contain time
        # (e.g., "2024-01-02 09:00:00" in a column named "Date")
        if has_date and not has_datetime and "date" in targets:
            # Find the source column name that maps to 'date'
            date_mapping = next((m for m in mappings if m.target_name == "date"), None)
            if date_mapping:
                # Sample a few values to check if they contain time
                sample_vals = df[date_mapping.source_name].dropna().astype(str).head(5)
                contains_time = any(":" in v for v in sample_vals)
                if contains_time:
                    # Promote date -> datetime
                    has_datetime = True
                    has_date = False
                    # Update the mapping's target_name
                    date_mapping.target_name = "datetime"
                    date_mapping.parser_type = "datetime"
                    targets = {m.target_name for m in mappings}  # refresh
                    self.logger.info(f"Promoted 'date' column to 'datetime' (values contain time)")
        
        mapping = SchemaMapping(
            mappings=mappings,
            has_datetime=has_datetime,
            has_separate_date_time=has_date and has_time and not has_datetime,
            date_column="date" if has_date else None,          # TARGET name after rename
            time_column="time" if has_time else None,          # TARGET name after rename
            datetime_column="datetime" if has_datetime else None,  # TARGET name after rename
            volume_column="Volume" if "Volume" in targets else None,
            open_interest_column="OpenInterest" if "OpenInterest" in targets else None,
            price_columns=[m.target_name for m in mappings if m.target_name in ("Open", "High", "Low", "Close")],
        )
        
        # Valida colunas obrigatórias
        required = {"Open", "High", "Low", "Close"}
        missing = required - targets
        if missing:
            raise SchemaDetectionError(
                f"Colunas obrigatórias ausentes: {missing}. "
                f"Colunas encontradas: {targets}. CSV original: {list(df.columns)}"
            )
        
        self.logger.info(f"Schema detectado: {len(mappings)} colunas mapeadas, "
                        f"datetime={has_datetime}, date+time={has_date and has_time}, "
                        f"open_interest={mapping.open_interest_column is not None}")
        
        return mapping


# ============================================================================
# Parser de Valores (Formatos Brasileiros)
# ============================================================================

class ValueParser:
    """
    Converte valores numéricos do formato brasileiro para float/int padrão.
    
    Formatos suportados:
    - Preços (Price): 174.830 (ponto como decimal, 3 casas) 
                    → 174.830
                    → 1.234,56 (brasileiro com milhares) → 1234.56
                    → 123,45 (brasileiro) → 123.45
    - Volume: 839.333.113,00 (brasileiro completo) → 839333113
             1.234.567 (milhares com ponto) → 1234567
             1234567 (sem separador) → 1234567
    - OpenInterest: mesmo formato de volume
    """
    
    def __init__(self):
        self.logger = logging.getLogger(f"{__name__}.ValueParser")
    
    @staticmethod
    def _clean_raw(val: any) -> str:
        """Limpeza básica do valor bruto."""
        if pd.isna(val):
            return ""
        return str(val).strip().replace(" ", "")
    
    def parse_price(self, val: any) -> Optional[float]:
        """
        Converte valor de preço para float.
        
        Regras:
        - Se tem vírgula E ponto: assume brasileiro (1.234,56) → remove pontos, troca vírgula por ponto
        - Se só vírgula: assume decimal brasileiro (123,45) → troca vírgula por ponto
        - Se só pontos: assume decimal padrão com 3 casas (174.830) → mantém
        - Se nenhum: assume número direto
        """
        raw = self._clean_raw(val)
        if not raw:
            return None
        
        try:
            if "," in raw and "." in raw:
                # Formato brasileiro completo: 1.234,56
                raw = raw.replace(".", "").replace(",", ".")
            elif "," in raw:
                # Apenas vírgula como decimal: 123,45
                raw = raw.replace(",", ".")
            # else: apenas pontos ou sem separadores - assume padrão
            
            return float(raw)
        except ValueError as e:
            self.logger.warning(f"Falha ao converter preço '{val}': {e}")
            return None
    
    def parse_volume(self, val: any) -> Optional[int]:
        """
        Converte valor de volume para int.
        
        Volume usa separador de milhares (ponto) e decimal (vírgula).
        Em mercados futuros, volume costuma ser inteiro.
        """
        raw = self._clean_raw(val)
        if not raw:
            return None
        
        try:
            if "," in raw and "." in raw:
                # Brasileiro: 839.333.113,00
                raw = raw.replace(".", "").replace(",", ".")
            elif "," in raw:
                raw = raw.replace(",", ".")
            elif "." in raw:
                # Pode ser separador de milhares sem decimais: 1.234.567
                raw = raw.replace(".", "")
            
            return int(float(raw))  # float primeiro para lidar com ".00"
        except ValueError as e:
            self.logger.warning(f"Falha ao converter volume '{val}': {e}")
            return None
    
    def parse_open_interest(self, val: any) -> Optional[float]:
        """OpenInterest usa mesmo parsing de volume, mas retorna float."""
        raw = self._clean_raw(val)
        if not raw:
            return None
        
        try:
            if "," in raw and "." in raw:
                raw = raw.replace(".", "").replace(",", ".")
            elif "," in raw:
                raw = raw.replace(",", ".")
            elif "." in raw:
                raw = raw.replace(".", "")
            
            return float(raw)
        except ValueError as e:
            self.logger.warning(f"Falha ao converter OpenInterest '{val}': {e}")
            return None
    
    def parse_datetime(self, val: any, dayfirst: bool = True) -> Optional[pd.Timestamp]:
        """Converte string para Timestamp."""
        raw = self._clean_raw(val)
        if not raw:
            return None
        try:
            return pd.to_datetime(raw, dayfirst=dayfirst, errors="raise")
        except (ValueError, TypeError) as e:
            self.logger.warning(f"Falha ao converter datetime '{val}': {e}")
            return None
    
    def parse_date(self, val: any, dayfirst: bool = True) -> Optional[pd.Timestamp]:
        """Converte string de data para Timestamp (hora = 00:00:00)."""
        return self.parse_datetime(val, dayfirst=dayfirst)
    
    def parse_time(self, val: any) -> Optional[str]:
        """Retorna string de hora para combinação posterior."""
        raw = self._clean_raw(val)
        if not raw:
            return None
        # Normaliza formato de hora (HH:MM:SS ou HH:MM)
        try:
            # Tenta parsear para validar
            pd.to_datetime(raw, format="%H:%M:%S", errors="raise")
            return raw
        except ValueError:
            try:
                pd.to_datetime(raw, format="%H:%M", errors="raise")
                return raw + ":00"
            except ValueError:
                self.logger.warning(f"Formato de hora não reconhecido: '{val}'")
                return raw  # retorna como está, pandas tentará depois


# ============================================================================
# Unificador de Data/Hora
# ============================================================================

class DateTimeUnifier:
    """
    Unifica colunas de data e/ou hora em um único DatetimeIndex.
    
    Cenários suportados:
    1. Coluna 'datetime' já presente → usa direto
    2. Colunas 'date' + 'time' separadas → combina
    3. Apenas coluna 'date' → usa como datetime (hora = 00:00:00)
    4. Fallback: primeira coluna não-numérica → tenta como índice temporal
    """
    
    def __init__(self, dayfirst: bool = True):
        self.dayfirst = dayfirst
        self.logger = logging.getLogger(f"{__name__}.DateTimeUnifier")
    
    def unify(self, df: pd.DataFrame, mapping: SchemaMapping) -> pd.DataFrame:
        """
        Cria/garante coluna 'datetime' e define como índice DatetimeIndex.
        
        Args:
            df: DataFrame com colunas originais
            mapping: SchemaMapping detectado
            
        Returns:
            DataFrame com índice DatetimeIndex (nome 'datetime')
        """
        # Caso 1: datetime já existe e está mapeado
        if mapping.has_datetime and mapping.datetime_column:
            dt_col = mapping.datetime_column
            self.logger.debug(f"Usando coluna datetime existente: {dt_col}")
            df["datetime"] = _parse_datetime(df[dt_col], self.dayfirst)
        
        # Caso 2: date + time separadas
        elif mapping.has_separate_date_time and mapping.date_column and mapping.time_column:
            self.logger.debug(f"Combinando date ({mapping.date_column}) + time ({mapping.time_column})")
            date_series = df[mapping.date_column].astype(str)
            time_series = df[mapping.time_column].astype(str)
            combined = date_series + " " + time_series
            df["datetime"] = _parse_datetime(combined, self.dayfirst)
        
        # Caso 3: apenas date
        elif mapping.date_column:
            self.logger.debug(f"Usando apenas coluna date: {mapping.date_column}")
            df["datetime"] = _parse_datetime(df[mapping.date_column], self.dayfirst)
        
        # Caso 4: fallback - primeira coluna que parece temporal
        else:
            self.logger.warning("Nenhuma coluna de data/hora detectada, tentando primeira coluna como índice")
            first_col = df.columns[0]
            df["datetime"] = _parse_datetime(df[first_col], self.dayfirst)
        
        # Remove linhas com datetime inválido
        before = len(df)
        df = df.dropna(subset=["datetime"])
        after = len(df)
        if before != after:
            self.logger.warning(f"Removidas {before - after} linhas com datetime inválido")
        
        # Define índice
        df = df.set_index("datetime")
        df.index.name = "Date"  # backtesting.py espera 'Date' como nome do índice
        
        # Ordena (backtesting.py requer ordem cronológica crescente)
        df = df.sort_index()
        
        self.logger.info(f"DatetimeIndex criado: {len(df)} barras, "
                        f"de {df.index.min()} até {df.index.max()}")
        
        return df


# ============================================================================
# Conversor Principal
# ============================================================================


_ISO_LIKE = re.compile(r"^\s*\d{4}-\d{2}-\d{2}([ T].*)?\s*$")


def _parse_datetime(values, dayfirst: bool):
    """pd.to_datetime, applying `dayfirst` only where it can legitimately
    apply.

    An ISO-8601 date (YYYY-MM-DD) states its field order explicitly -
    there is nothing for dayfirst to disambiguate. pandas applies it
    regardless, and silently reads "2026-08-03" as 8 March 2026: month
    and day swap, every row lands in the wrong month, and because the
    swap is consistent the series still sorts correctly, so nothing
    looks wrong anywhere downstream.

    Found on a real WINQ26 export: four consecutive sessions
    (03-06/08/2026) were read as 08/03, 08/04, 08/05 and 08/06 of 2026 -
    four dates a month apart instead of four consecutive days. That is
    the exact input every session rule consumes: DAY-order expiry at a
    session boundary, per-day grouping, walk-forward windows, the
    trade-list timestamps shown in the UI.

    Rows are classified individually, so a file mixing ISO and
    dd/mm/yyyy rows still parses both correctly.
    """
    text = values.astype(str)
    iso = text.str.match(_ISO_LIKE)
    iso = iso.fillna(False) if hasattr(iso, "fillna") else iso
    if bool(iso.all()):
        return pd.to_datetime(text, errors="coerce")
    if not bool(iso.any()):
        return pd.to_datetime(text, dayfirst=dayfirst, errors="coerce")
    out = pd.to_datetime(text.where(~iso), dayfirst=dayfirst, errors="coerce")
    return out.fillna(pd.to_datetime(text.where(iso), errors="coerce"))


class ProfitCSVConverter:
    """
    Conversor principal: orquestra todo o pipeline Profit Pro → backtesting.py.
    
    Pipeline:
    1. CSVLoader.carregar() → DataFrame bruto (detecção encoding/separador/metadados)
    2. SchemaDetector.detect() → SchemaMapping (mapeamento colunas)
    3. Aplica rename (colunas Profit → padrão)
    4. ValueParser.parse_*() → converte valores para tipos corretos
    5. DateTimeUnifier.unify() → cria DatetimeIndex
    6. Seleciona/ordena colunas finais
    7. Retorna DataFrame com Open, High, Low, Close e Volume, indexado por data
    
    Attributes:
        csv_loader: Instância de CSVLoader (pode ser injetada para testes)
        schema_detector: Instância de SchemaDetector
        value_parser: Instância de ValueParser
        datetime_unifier: Instância de DateTimeUnifier
        dayfirst: Se True, assume DD/MM/YYYY (padrão Brasil)
    """
    
    # Colunas finais obrigatórias na ordem esperada
    FINAL_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
    OPTIONAL_COLUMNS = ["OpenInterest"]
    
    def __init__(
        self,
        csv_loader: Optional[CSVLoader] = None,
        dayfirst: bool = True,
    ):
        self.csv_loader = csv_loader or CSVLoader()
        self.schema_detector = SchemaDetector()
        self.value_parser = ValueParser()
        self.datetime_unifier = DateTimeUnifier(dayfirst=dayfirst)
        self.dayfirst = dayfirst
        self.logger = logging.getLogger(f"{__name__}.ProfitCSVConverter")
    
    def convert_file(
        self,
        csv_path: Path,
        encoding: Optional[str] = None,
        separator: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Converte arquivo CSV do Profit Pro para DataFrame pronto para backtesting.py.
        
        Args:
            csv_path: Caminho do arquivo CSV
            encoding: Força encoding (None = auto-detect)
            separator: Força separador (None = auto-detect)
            
        Returns:
            DataFrame com:
                - Índice: DatetimeIndex (nome 'Date')
                - Colunas: Open, High, Low, Close, Volume [, OpenInterest]
                - Tipos: float (OHLC), int (Volume), float (OpenInterest)
                - Ordenado cronologicamente
                
        Raises:
            CSVConversionError: Se falhar em qualquer etapa
        """
        self.logger.info(f"Iniciando conversão: {csv_path}")
        
        try:
            # 1. Carrega CSV bruto (auto-detect encoding/separador/metadados)
            df_raw = self.csv_loader.carregar(
                csv_path, 
                encoding=encoding, 
                separador=separator
            )
            
            # 2. Detecta schema
            mapping = self.schema_detector.detect(df_raw)
            
            # 3. Renomeia colunas para padrão
            rename_dict = mapping.to_dict()
            df = df_raw.rename(columns=rename_dict)
            self.logger.debug(f"Colunas após rename: {list(df.columns)}")
            
            # 4. Converte valores numéricos
            df = self._parse_numeric_columns(df, mapping)
            
            # 5. Unifica datetime e cria índice
            df = self.datetime_unifier.unify(df, mapping)
            
            # 6. Seleciona colunas finais na ordem correta
            df = self._select_final_columns(df, mapping)
            
            # 7. Remove NaN em OHLC (backtesting.py exige)
            df = self._drop_invalid_rows(df)
            
            self.logger.info(
                f"Conversão concluída: {len(df)} barras válidas, "
                f"colunas: {list(df.columns)}, "
                f"índice: {df.index.dtype}"
            )
            
            return df
            
        except (CSVDetectionError, CSVLoadError, SchemaDetectionError) as e:
            raise CSVConversionError(f"Erro na conversão de {csv_path}: {e}") from e
        except Exception as e:
            self.logger.exception(f"Erro inesperado na conversão de {csv_path}")
            raise CSVConversionError(f"Erro inesperado: {e}") from e
    
    def convert_text(
        self,
        csv_text: str,
        filename: str = "memory.csv",
    ) -> pd.DataFrame:
        """
        Converte string CSV (já carregada em memória) para DataFrame.
        
        Útil para APIs que recebem CSV via POST.
        
        Args:
            csv_text: Conteúdo do CSV como string
            filename: Nome fictício para logs
            
        Returns:
            DataFrame pronto para backtesting.py
        """
        self.logger.info(f"Convertendo CSV em memória ({len(csv_text)} chars)")
        
        # Detecta separador na primeira linha não-metadado
        lines = csv_text.splitlines()
        sep = ";"
        first_data_line = None
        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue
            # Metadata lines (Conta:, Titular:, etc.) — no separator, has ":"
            if ":" in stripped and not any(s in stripped for s in (";", ",")):
                continue
            # Found a real data/header line
            first_data_line = stripped
            if stripped.count(";") >= stripped.count(","):
                sep = ";"
            else:
                sep = ","
            break
        if first_data_line is None:
            raise CSVConversionError("CSV vazio ou contém apenas metadados")
        
        # Pulamos as linhas que são cabeçalho e metadados — usar comment/mangle
        # Abordagem: pulamos linhas que não contêm o separador na primeira coluna
        # Melhor: usar skiprows automático baseado em detecção
        skip_rows = 0
        for line in lines:
            stripped = line.strip()
            if not stripped:
                skip_rows += 1
                continue
            # If no separator and has ":", it's metadata
            if sep not in stripped and ":" in stripped:
                skip_rows += 1
                continue
            break  # first actual row with separator
        if skip_rows > 0:
            self.logger.info(f"Pulando {skip_rows} linhas de metadados")

        # Carrega com encoding UTF-8 (padrão web)
        try:
            headerless_names = self._detect_headerless_minute_bar_columns(first_data_line, sep)
            df_raw = pd.read_csv(
                io.StringIO(csv_text),
                sep=sep,
                encoding="utf-8",
                engine="python",
                skipinitialspace=True,
                on_bad_lines="warn",
                skiprows=skip_rows if skip_rows > 0 else None,
                header=None if headerless_names else 0,
                names=headerless_names,
            )
            if headerless_names:
                self.logger.info(
                    "CSV sem cabecalho detectado (export de barras minuto do "
                    "Profit: Ativo;Data;Hora;Abertura;Maxima;Minima;"
                    "Fechamento;VolFin;Qtd, sem nomes de coluna) - lido "
                    "posicionalmente."
                )
        except Exception as e:
            raise CSVConversionError(f"Falha ao parsear CSV em memória: {e}") from e
        
        # Pipeline comum a partir do DataFrame bruto
        return self._convert_dataframe(df_raw, filename)

    # Ativo;Data;Hora;Abertura;Maxima;Minima;Fechamento;VolFin;Qtd - a real
    # Profit Pro minute-bar export (confirmed against a genuine WINQ26 file,
    # 38k rows) that ships with NO header row at all: the first line is
    # already data (e.g. "WINQ26;31/07/2026;18:24:00;178625,00;178725,00;
    # 178590,00;178725,00;563451773,00;15764"). Without this check,
    # pd.read_csv's default header=0 silently treats that first data row as
    # column NAMES - pandas then mangles the duplicate "178725,00" value
    # into "178725,00"/"178725,00.1", SchemaDetector finds zero recognizable
    # columns, and the request died as an uncaught 500 (see routes.py's
    # CSVConversionError handling, added alongside this).
    _HEADERLESS_DATE_RE = re.compile(r"^\d{1,2}/\d{1,2}/\d{4}$")
    _HEADERLESS_TIME_RE = re.compile(r"^\d{1,2}:\d{2}(:\d{2})?$")
    _HEADERLESS_PRICE_RE = re.compile(r"^\d+([.,]\d+)?$")

    @classmethod
    def _detect_headerless_minute_bar_columns(cls, first_data_line: str, sep: str) -> Optional[list[str]]:
        """Returns positional column names if `first_data_line` matches the
        headerless Ativo;Data;Hora;O;H;L;C;VolFin;Qtd shape, else None (the
        normal header=0 path handles every other supported format).

        The 5 numeric fields deliberately only need to look numeric, not
        parse as valid OHLC (e.g. High >= Low) - this runs before any value
        parsing, and the real goal is just "is the FIRST row data instead
        of a header", not "is this row internally consistent"."""
        fields = [f.strip() for f in first_data_line.split(sep)]
        if len(fields) != 9:
            return None
        _, data, hora, abertura, maxima, minima, fechamento, volfin, qtd = fields
        if not cls._HEADERLESS_DATE_RE.match(data):
            return None
        if not cls._HEADERLESS_TIME_RE.match(hora):
            return None
        if not all(cls._HEADERLESS_PRICE_RE.match(v) for v in (abertura, maxima, minima, fechamento, volfin)):
            return None
        if not qtd.isdigit():
            return None
        # "Volume" here (not "VolFin") to land directly on SchemaDetector's
        # target name - "Qtd" is ALSO one of its aliases for Volume
        # (COLUMN_ALIASES), so naming this column "Volume" first and
        # leaving Qtd's own name unmapped is what makes detect() prefer
        # the real financial volume over the trade count, matching the
        # scale every other working format in this codebase already uses
        # (hundreds of millions, not low thousands).
        return ["Ativo", "Data", "Hora", "Open", "High", "Low", "Close", "Volume", "Qtd"]

    def _convert_dataframe(self, df_raw: pd.DataFrame, source_name: str) -> pd.DataFrame:
        """Pipeline comum a partir de DataFrame já carregado."""
        try:
            # 1. Detecta schema
            mapping = self.schema_detector.detect(df_raw)
            
            # 2. Renomeia
            df = df_raw.rename(columns=mapping.to_dict())
            
            # 3. Converte numéricos
            df = self._parse_numeric_columns(df, mapping)
            
            # 4. Unifica datetime
            df = self.datetime_unifier.unify(df, mapping)
            
            # 5. Seleciona colunas finais
            df = self._select_final_columns(df, mapping)
            
            # 6. Remove inválidos
            df = self._drop_invalid_rows(df)
            
            self.logger.info(f"Conversão de '{source_name}' concluída: {len(df)} barras")
            return df
            
        except SchemaDetectionError as e:
            raise CSVConversionError(f"Erro de schema em '{source_name}': {e}") from e
        except Exception as e:
            self.logger.exception(f"Erro inesperado convertendo '{source_name}'")
            raise CSVConversionError(f"Erro inesperado: {e}") from e
    
    def _parse_numeric_columns(self, df: pd.DataFrame, mapping: SchemaMapping) -> pd.DataFrame:
        """Aplica parsers apropriados a cada coluna mapeada."""
        for col_mapping in mapping.mappings:
            source = col_mapping.source_name
            target = col_mapping.target_name
            parser_type = col_mapping.parser_type
            
            # After rename, the column is named by target_name
            # Check if the column exists (pre-rename source or post-rename target)
            col_in_df = target if target in df.columns else source if source in df.columns else None
            if col_in_df is None:
                continue
            
            if parser_type == "price":
                df[target] = df[col_in_df].apply(self.value_parser.parse_price)
            elif parser_type == "volume":
                df[target] = df[col_in_df].apply(self.value_parser.parse_volume)
            elif parser_type == "open_interest":
                df[target] = df[col_in_df].apply(self.value_parser.parse_open_interest)
            # datetime/date/time são tratados pelo DateTimeUnifier
        
        # Log de conversões
        for target in ("Open", "High", "Low", "Close", "Volume"):
            if target in df.columns:
                nulls = df[target].isna().sum()
                if nulls:
                    self.logger.warning(f"Coluna '{target}': {nulls} valores NaN após parsing")
        
        return df
    
    def _select_final_columns(self, df: pd.DataFrame, mapping: SchemaMapping) -> pd.DataFrame:
        """Seleciona e ordena colunas finais obrigatórias + opcionais."""
        # Colunas que devem existir
        available = [c for c in self.FINAL_COLUMNS if c in df.columns]
        missing = [c for c in self.FINAL_COLUMNS if c not in df.columns]
        
        if missing:
            raise CSVConversionError(
                f"Colunas obrigatórias ausentes após conversão: {missing}. "
                f"Disponíveis: {available}"
            )
        
        # Adiciona OpenInterest se presente
        optional = []
        if mapping.open_interest_column and "OpenInterest" in df.columns:
            optional.append("OpenInterest")
        
        final_cols = available + optional
        return df[final_cols].copy()
    
    def _drop_invalid_rows(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove linhas com NaN em colunas OHLC (obrigatório para backtesting.py)."""
        ohlc_cols = ["Open", "High", "Low", "Close"]
        before = len(df)
        df = df.dropna(subset=ohlc_cols)
        after = len(df)
        if before != after:
            self.logger.warning(f"Removidas {before - after} linhas com NaN em OHLC")
        return df


# ============================================================================
# Função de Conveniência (API Simples)
# ============================================================================

def convert_profit_csv(
    csv_path: Path,
    dayfirst: bool = True,
    encoding: Optional[str] = None,
    separator: Optional[str] = None,
) -> pd.DataFrame:
    """
    Função de conveniência para conversão rápida de arquivo.
    
    Args:
        csv_path: Caminho do arquivo CSV do Profit Pro
        dayfirst: True para DD/MM/YYYY (Brasil), False para MM/DD/YYYY
        encoding: Força encoding (None = auto)
        separator: Força separador (None = auto)
        
    Returns:
        DataFrame com Open, High, Low, Close e Volume, indexado por data
        
    Example:
        df = convert_profit_csv(Path("WDO_2024.csv"))
        print(df.head())
    """
    converter = ProfitCSVConverter(dayfirst=dayfirst)
    return converter.convert_file(csv_path, encoding=encoding, separator=separator)


def convert_profit_csv_text(
    csv_text: str,
    dayfirst: bool = True,
    filename: str = "api.csv",
) -> pd.DataFrame:
    """
    Função de conveniência para conversão de string CSV (ex: upload via API).
    
    Args:
        csv_text: Conteúdo do CSV como string
        dayfirst: True para DD/MM/YYYY (Brasil)
        filename: Nome para logs
        
    Returns:
        DataFrame com Open, High, Low, Close e Volume, indexado por data
    """
    converter = ProfitCSVConverter(dayfirst=dayfirst)
    return converter.convert_text(csv_text, filename=filename)


# ============================================================================
# CLI
# ============================================================================

def _cli() -> None:
    """Interface de linha de comando para conversão em lote."""
    import argparse
    import sys

    # Saida redirecionada no Windows vira cp1252, que nao tem "→": o --help
    # morria com UnicodeEncodeError. Troca o caractere em vez de cair.
    for fluxo in (sys.stdout, sys.stderr):
        if hasattr(fluxo, "reconfigure"):
            fluxo.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(
        description="Conversor CSV Profit Pro → backtesting.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  %(prog)s arquivo.csv                    # Converte e salva como arquivo_converted.csv
  %(prog)s arquivo.csv -o saida.csv       # Especifica arquivo de saída
  %(prog)s /diretorio/*.csv -d /saida     # Batch: converte todos CSVs do diretório
  %(prog)s arquivo.csv --dayfirst=false   # Formato data MM/DD/YYYY (EUA)
        """,
    )
    
    parser.add_argument(
        "input", 
        help="Arquivo CSV ou padrão glob (ex: dados/*.csv)"
    )
    parser.add_argument(
        "-o", "--output", 
        help="Arquivo de saída (padrão: <input>_converted.csv)"
    )
    parser.add_argument(
        "-d", "--output-dir",
        help="Diretório de saída para batch (padrão: mesmo do input)"
    )
    parser.add_argument(
        "--dayfirst", 
        type=lambda x: x.lower() == "true",
        default=True,
        help="Formato data DD/MM/YYYY (default: true)"
    )
    parser.add_argument(
        "--encoding",
        help="Força encoding (default: auto-detect)"
    )
    parser.add_argument(
        "--separator", "--sep",
        help="Força separador (default: auto-detect)"
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Logs detalhados"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Apenas mostra o que faria, não escreve arquivos"
    )
    
    args = parser.parse_args()
    
    # Configura logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S"
    )
    
    converter = ProfitCSVConverter(dayfirst=args.dayfirst)
    
    # Resolve arquivos de entrada
    input_path = Path(args.input)
    if input_path.is_dir() or "*" in args.input:
        # Padrão glob
        from glob import glob
        files = [Path(f) for f in glob(str(input_path))]
    else:
        files = [input_path]
    
    if not files:
        print(f"Nenhum arquivo encontrado: {args.input}", file=sys.stderr)
        sys.exit(1)
    
    # Processa cada arquivo
    output_dir = Path(args.output_dir) if args.output_dir else None
    
    for csv_file in files:
        if not csv_file.exists():
            print(f"Arquivo não encontrado: {csv_file}", file=sys.stderr)
            continue
        
        try:
            print(f"Convertendo: {csv_file.name}...")
            df = converter.convert_file(
                csv_file, 
                encoding=args.encoding, 
                separator=args.separator
            )
            
            # Define saída
            if args.output and len(files) == 1:
                out_file = Path(args.output)
            elif output_dir:
                out_file = output_dir / f"{csv_file.stem}_converted.csv"
            else:
                out_file = csv_file.parent / f"{csv_file.stem}_converted.csv"
            
            if args.dry_run:
                print(f"  [DRY-RUN] Salvaria em: {out_file}")
                print(f"  Shape: {df.shape}, Colunas: {list(df.columns)}")
                print(f"  Período: {df.index.min()} → {df.index.max()}")
                continue
            
            # Salva CSV pronto para backtesting.py
            # backtesting.py espera CSV com índice Date (DatetimeIndex)
            df.to_csv(out_file, index_label="Date")
            print(f"  ✓ Salvo: {out_file} ({len(df)} barras)")
            
        except CSVConversionError as e:
            print(f"  ✗ Erro: {e}", file=sys.stderr)
        except Exception as e:
            print(f"  ✗ Erro inesperado: {e}", file=sys.stderr)
            if args.verbose:
                import traceback
                traceback.print_exc()


if __name__ == "__main__":
    _cli()