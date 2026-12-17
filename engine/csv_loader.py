"""
Módulo responsável por carregar arquivos CSV do Profit.

Este módulo implementa:
- Varredura automática de arquivos CSV em diretórios
- Detecção automática de encoding (UTF-8, Latin-1, CP1252, etc.)
- Detecção automática de separador (;, ,, \t, |)
- Carregamento robusto com tratamento de erros
"""

import chardet
from pathlib import Path
from typing import Optional
import logging

import pandas as pd

from engine.config import (
    RAW_DIR,
    ENCODING_CANDIDATES,
    SEPARATOR_CANDIDATES,
    CSV_PATTERN,
)


logger = logging.getLogger(__name__)


class CSVDetectionError(Exception):
    """Exceção levantada quando falha na detecção de encoding/separador."""

    pass


class CSVLoadError(Exception):
    """Exceção levantada quando falha no carregamento do CSV."""

    pass


class CSVLoader:
    """
    Carregador de arquivos CSV do Profit.

    Este classe implementa o padrão Single Responsibility, sendo
    responsável apenas por localizar e carregar arquivos CSV brutos.

    Exemplo:
        loader = CSVLoader()
        arquivos = loader.listar_arquivos()
        for arquivo in arquivos:
            df = loader.carregar(arquivo)
    """

    def __init__(self, raw_dir: Optional[Path] = None) -> None:
        """
        Inicializa o CSVLoader.

        Args:
            raw_dir: Diretório onde estão os arquivos CSV brutos.
                     Se None, usa RAW_DIR do config.
        """
        self.raw_dir = raw_dir if raw_dir else RAW_DIR
        logger.info(f"CSVLoader inicializado com diretório: {self.raw_dir}")

    def listar_arquivos(self) -> list[Path]:
        """
        Lista todos os arquivos CSV no diretório raw.

        Returns:
            list[Path]: Lista de caminhos absolutos dos arquivos CSV.

        Raises:
            FileNotFoundError: Se o diretório raw não existir.
        """
        if not self.raw_dir.exists():
            logger.error(f"Diretório raw não encontrado: {self.raw_dir}")
            raise FileNotFoundError(f"Diretório não encontrado: {self.raw_dir}")

        arquivos = list(self.raw_dir.glob(CSV_PATTERN))
        logger.info(f"Encontrados {len(arquivos)} arquivo(s) CSV em {self.raw_dir}")

        # Ordena por nome para processamento previsível
        arquivos.sort(key=lambda p: p.name)
        return arquivos

    def detectar_encoding(self, caminho: Path, bytes_limit: int = 100000) -> str:
        """
        Detecta automaticamente o encoding do arquivo.

        Estratégia:
        1. Usa chardet para análise probabilística
        2. Se confiança > 0.7, usa o encoding detectado
        3. Caso contrário, testa candidatos em ordem de prioridade

        Args:
            caminho: Caminho do arquivo CSV.
            bytes_limit: Máximo de bytes para análise (performance).

        Returns:
            str: Encoding detectado.

        Raises:
            CSVDetectionError: Se não conseguir detectar encoding.
        """
        logger.debug(f"Detectando encoding para: {caminho.name}")

        # Leitura binária para detecção
        with open(caminho, "rb") as f:
            raw_data = f.read(bytes_limit)

        # Tenta detecção com chardet
        detecao = chardet.detect(raw_data)

        if detecao["confidence"] and detecao["confidence"] > 0.7:
            encoding = detecao["encoding"]
            logger.debug(
                f"Encoding detectado por chardet: {encoding} "
                f"(confiança: {detecao['confidence']:.2f})"
            )
            return encoding

        # Fallback: testa candidatos em ordem
        logger.debug("Chardet inconclusivo, testando candidatos...")
        for encoding in ENCODING_CANDIDATES:
            try:
                with open(caminho, "r", encoding=encoding) as f:
                    f.read(10000)  # Lê pequena amostra
                logger.debug(f"Encoding válido encontrado: {encoding}")
                return encoding
            except (UnicodeDecodeError, UnicodeError):
                continue

        raise CSVDetectionError(
            f"Não foi possível detectar encoding para {caminho.name}. "
            f"Encoding detectado pelo chardet: {detecao}"
        )

    def detectar_separador(
        self, caminho: Path, encoding: str, linhas_amostra: int = 10
    ) -> str:
        """
        Detecta automaticamente o separador do CSV.
        
        Pula linhas de metadados (linhas sem separador que contêm ":").

        Estratégia:
        1. Lê primeiras linhas (pulando metadados)
        2. Conta ocorrências de cada candidato
        3. Retorna o mais consistente

        Args:
            caminho: Caminho do arquivo CSV.
            encoding: Encoding já detectado.
            linhas_amostra: Número de linhas para amostragem.

        Returns:
            str: Separador detectado.

        Raises:
            CSVDetectionError: Se não conseguir detectar separador.
        """
        logger.debug(f"Detectando separador para: {caminho.name}")

        with open(caminho, "r", encoding=encoding) as f:
            # Pula linhas de metadados (sem separador, com ":")
            linhas = []
            for linha in f:
                linha = linha.strip()
                # Pula se for metadado (não tem separador mas tem ":")
                if linha and (":" in linha) and not any(sep in linha for sep in SEPARATOR_CANDIDATES):
                    continue
                # Adiciona linha de dado/cabeçalho
                linhas.append(linha)
                if len(linhas) >= linhas_amostra:
                    break

        # Conta ocorrências de cada separador
        contagens = {sep: 0 for sep in SEPARATOR_CANDIDATES}
        consistencia = {sep: [] for sep in SEPARATOR_CANDIDATES}

        for linha in linhas:
            for sep in SEPARATOR_CANDIDATES:
                count = linha.count(sep)
                contagens[sep] += count
                consistencia[sep].append(count)

        # Verifica consistência (mesmo número de colunas em todas as linhas)
        candidato_ideal = None
        max_consistencia = 0

        for sep in SEPARATOR_CANDIDATES:
            if contagens[sep] == 0:
                continue

            # Calcula variância - ideal é 0 (todas linhas com mesmo número)
            counts = consistencia[sep]
            if len(counts) > 1:
                media = sum(counts) / len(counts)
                variancia = sum((c - media) ** 2 for c in counts) / len(counts)

                # Penaliza alta variância
                score = contagens[sep] / (1 + variancia)
            else:
                score = contagens[sep]

            if score > max_consistencia:
                max_consistencia = score
                candidato_ideal = sep

        if candidato_ideal:
            logger.debug(f"Separador detectado: '{candidato_ideal}'")
            return candidato_ideal

        raise CSVDetectionError(
            f"Não foi possível detectar separador para {caminho.name}"
        )

    def carregar(
        self,
        caminho: Path,
        encoding: Optional[str] = None,
        separador: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Carrega um arquivo CSV em um DataFrame pandas.

        Args:
            caminho: Caminho do arquivo CSV.
            encoding: Encoding do arquivo (detectado automaticamente se None).
            separador: Separador do CSV (detectado automaticamente se None).

        Returns:
            pd.DataFrame: DataFrame com os dados do CSV.

        Raises:
            CSVLoadError: Se falhar ao carregar o arquivo.
        """
        logger.info(f"Carregando arquivo: {caminho.name}")

        try:
            # Detecção automática se não fornecido
            if encoding is None:
                encoding = self.detectar_encoding(caminho)

            # Primeiro detecta o separador na primeira linha com dados
            if separador is None:
                separador = self.detectar_separador(caminho, encoding)

            logger.debug(
                f"Carregando com encoding={encoding}, separador='{separador}'"
            )

            # Detectar se é CSV do Profit Pro com metadados
            # (linhas iniciais como "Conta:", "Titular:", etc.)
            skip_rows = self._detectar_linhas_metadados(caminho, encoding, separador)
            
            if skip_rows > 0:
                logger.info(f"Detectadas {skip_rows} linhas de metadados - serão puladas")

            # Carrega o CSV
            df = pd.read_csv(
                caminho,
                sep=separador,
                encoding=encoding,
                engine="python",  # Mais robusto para separadores variados
                skipinitialspace=True,  # Remove espaços após separador
                on_bad_lines="warn",  # Avisa mas não falha em linhas problemáticas
                skiprows=skip_rows if skip_rows > 0 else None,
            )

            logger.info(f"CSV carregado com sucesso: {df.shape[0]} linhas, "
                       f"{df.shape[1]} colunas")
            return df

        except FileNotFoundError:
            logger.error(f"Arquivo não encontrado: {caminho}")
            raise CSVLoadError(f"Arquivo não encontrado: {caminho}")
        except pd.errors.EmptyDataError:
            logger.error(f"Arquivo vazio: {caminho}")
            raise CSVLoadError(f"Arquivo vazio: {caminho}")
        except Exception as e:
            logger.error(f"Erro ao carregar CSV {caminho.name}: {str(e)}")
            raise CSVLoadError(f"Erro ao carregar {caminho.name}: {str(e)}")

    def _detectar_linhas_metadados(
        self, caminho: Path, encoding: str, separador: str
    ) -> int:
        """
        Detecta número de linhas de metadados no início do arquivo.
        
        CSVs do Profit Pro podem ter linhas como:
        - Conta: xxx
        - Titular: yyy
        - Data Inicial: zzz
        
        Args:
            caminho: Caminho do arquivo.
            encoding: Encoding detectado.
            separador: Separador detectado.
            
        Returns:
            int: Número de linhas a pular (0 se não houver metadados).
        """
        with open(caminho, "r", encoding=encoding) as f:
            linhas_metadados = 0
            
            for linha in f:
                linha = linha.strip()
                
                # Linha vazia conta como parte dos metadados se estiver no início
                if not linha:
                    linhas_metadados += 1
                    continue
                
                # Se linha NÃO contiver o separador e contiver ":", é metadado
                if separador not in linha and ":" in linha:
                    linhas_metadados += 1
                else:
                    # Chegou no cabeçalho real (tem separador)
                    break
                    
                # Limite de segurança: máximo 20 linhas de metadados
                if linhas_metadados >= 20:
                    break
        
        return linhas_metadados

    def carregar_todos(
        self,
    ) -> dict[Path, pd.DataFrame]:
        """
        Carrega todos os arquivos CSV do diretório raw.

        Returns:
            dict[Path, pd.DataFrame]: Mapeamento caminho -> DataFrame.
                                     Arquivos com erro são pulados e logged.
        """
        arquivos = self.listar_arquivos()
        resultados = {}

        for arquivo in arquivos:
            try:
                df = self.carregar(arquivo)
                resultados[arquivo] = df
            except (CSVDetectionError, CSVLoadError) as e:
                logger.warning(f"Pulando arquivo {arquivo.name}: {str(e)}")
                continue

        logger.info(
            f"Carregamento concluído: {len(resultados)}/{len(arquivos)} "
            f"arquivos processados"
        )
        return resultados