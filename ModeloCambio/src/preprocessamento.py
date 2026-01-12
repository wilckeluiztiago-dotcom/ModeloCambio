#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo 10: Pré-processamento de Dados
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Callable
from dataclasses import dataclass
from scipy import stats
from scipy.interpolate import interp1d
import warnings

@dataclass
class ConfiguracaoPreprocessamento:
    """Configuração de pré-processamento."""
    max_missing_ratio: float = 0.3
    metodo_interpolacao: str = "linear"
    detectar_outliers: bool = True
    metodo_outliers: str = "iqr"
    limiar_outliers: float = 3.0
    suavizar_serie: bool = False
    janela_suavizacao: int = 5

class TratadorMissing:
    """Tratador de valores faltantes."""
    
    @staticmethod
    def contar_missing(df: pd.DataFrame) -> pd.Series:
        """Conta valores faltantes por coluna."""
        return df.isnull().sum()
    
    @staticmethod
    def proporcao_missing(df: pd.DataFrame) -> pd.Series:
        """Calcula proporção de valores faltantes."""
        return df.isnull().mean()
    
    @staticmethod
    def remover_colunas_excesso_missing(df: pd.DataFrame, limiar: float = 0.5) -> pd.DataFrame:
        """Remove colunas com excesso de missing."""
        proporcao = df.isnull().mean()
        colunas_manter = proporcao[proporcao <= limiar].index
        removidas = proporcao[proporcao > limiar].index.tolist()
        if removidas:
            print(f"Colunas removidas por excesso de missing: {removidas}")
        return df[colunas_manter]
    
    @staticmethod
    def interpolar(df: pd.DataFrame, metodo: str = "linear", limite: int = 10) -> pd.DataFrame:
        """Interpola valores faltantes."""
        return df.interpolate(method=metodo, limit=limite)
    
    @staticmethod
    def preencher_forward(df: pd.DataFrame, limite: int = 5) -> pd.DataFrame:
        """Preenche com valor anterior (forward fill)."""
        return df.fillna(method='ffill', limit=limite)
    
    @staticmethod
    def preencher_backward(df: pd.DataFrame, limite: int = 5) -> pd.DataFrame:
        """Preenche com próximo valor (backward fill)."""
        return df.fillna(method='bfill', limit=limite)
    
    @staticmethod
    def preencher_media_movel(df: pd.DataFrame, janela: int = 5) -> pd.DataFrame:
        """Preenche com média móvel."""
        resultado = df.copy()
        for coluna in resultado.columns:
            mascara = resultado[coluna].isnull()
            media_movel = resultado[coluna].rolling(window=janela, min_periods=1).mean()
            resultado.loc[mascara, coluna] = media_movel[mascara]
        return resultado

class DetectorOutliers:
    """Detector de outliers em séries temporais."""
    
    @staticmethod
    def detectar_iqr(serie: pd.Series, limiar: float = 1.5) -> pd.Series:
        """Detecta outliers pelo método IQR."""
        q1 = serie.quantile(0.25)
        q3 = serie.quantile(0.75)
        iqr = q3 - q1
        limite_inferior = q1 - limiar * iqr
        limite_superior = q3 + limiar * iqr
        return (serie < limite_inferior) | (serie > limite_superior)
    
    @staticmethod
    def detectar_zscore(serie: pd.Series, limiar: float = 3.0) -> pd.Series:
        """Detecta outliers pelo Z-score."""
        z_scores = np.abs(stats.zscore(serie.dropna()))
        mascara = pd.Series(False, index=serie.index)
        mascara[serie.notna()] = z_scores > limiar
        return mascara
    
    @staticmethod
    def detectar_mad(serie: pd.Series, limiar: float = 3.5) -> pd.Series:
        """Detecta outliers pelo MAD (Median Absolute Deviation)."""
        mediana = serie.median()
        mad = np.median(np.abs(serie - mediana))
        mad_modificado = 0.6745 * (serie - mediana) / mad if mad > 0 else pd.Series(0, index=serie.index)
        return np.abs(mad_modificado) > limiar
    
    @staticmethod
    def detectar_rolling(serie: pd.Series, janela: int = 21, limiar: float = 3.0) -> pd.Series:
        """Detecta outliers com janela móvel."""
        media_movel = serie.rolling(window=janela, center=True).mean()
        std_movel = serie.rolling(window=janela, center=True).std()
        z_movel = (serie - media_movel) / std_movel
        return np.abs(z_movel) > limiar
    
    @staticmethod
    def tratar_outliers(serie: pd.Series, mascara: pd.Series, metodo: str = "winsorize") -> pd.Series:
        """Trata outliers detectados."""
        resultado = serie.copy()
        
        if metodo == "nan":
            resultado[mascara] = np.nan
        elif metodo == "winsorize":
            limite_inferior = serie.quantile(0.01)
            limite_superior = serie.quantile(0.99)
            resultado = resultado.clip(limite_inferior, limite_superior)
        elif metodo == "media":
            resultado[mascara] = serie.mean()
        elif metodo == "mediana":
            resultado[mascara] = serie.median()
        elif metodo == "interpolacao":
            resultado[mascara] = np.nan
            resultado = resultado.interpolate(method='linear')
        
        return resultado

class TransformadorSeries:
    """Transformador de séries temporais."""
    
    @staticmethod
    def log(serie: pd.Series) -> pd.Series:
        """Transformação logarítmica."""
        return np.log(serie.clip(lower=1e-10))
    
    @staticmethod
    def log_retorno(serie: pd.Series) -> pd.Series:
        """Retorno logarítmico."""
        return np.log(serie / serie.shift(1))
    
    @staticmethod
    def diferenca(serie: pd.Series, ordem: int = 1) -> pd.Series:
        """Diferenciação."""
        return serie.diff(ordem)
    
    @staticmethod
    def diferenca_percentual(serie: pd.Series) -> pd.Series:
        """Variação percentual."""
        return serie.pct_change()
    
    @staticmethod
    def box_cox(serie: pd.Series) -> Tuple[pd.Series, float]:
        """Transformação Box-Cox."""
        serie_positiva = serie - serie.min() + 1
        valores_transformados, lambda_param = stats.boxcox(serie_positiva.dropna())
        resultado = pd.Series(np.nan, index=serie.index)
        resultado[serie.notna()] = valores_transformados
        return resultado, lambda_param
    
    @staticmethod
    def inverter_box_cox(serie: pd.Series, lambda_param: float, minimo_original: float) -> pd.Series:
        """Inverte transformação Box-Cox."""
        if lambda_param == 0:
            invertido = np.exp(serie)
        else:
            invertido = np.power(lambda_param * serie + 1, 1 / lambda_param)
        return invertido + minimo_original - 1

class SuavizadorSeries:
    """Suavização de séries temporais."""
    
    @staticmethod
    def media_movel(serie: pd.Series, janela: int = 5) -> pd.Series:
        """Suavização por média móvel simples."""
        return serie.rolling(window=janela, center=True).mean()
    
    @staticmethod
    def media_movel_exponencial(serie: pd.Series, span: int = 5) -> pd.Series:
        """Suavização por média móvel exponencial."""
        return serie.ewm(span=span, adjust=False).mean()
    
    @staticmethod
    def hodrick_prescott(serie: pd.Series, lamb: float = 1600) -> Tuple[pd.Series, pd.Series]:
        """Filtro Hodrick-Prescott."""
        try:
            from statsmodels.tsa.filters.hp_filter import hpfilter
            ciclo, tendencia = hpfilter(serie.dropna(), lamb=lamb)
            resultado_tendencia = pd.Series(np.nan, index=serie.index)
            resultado_ciclo = pd.Series(np.nan, index=serie.index)
            resultado_tendencia[serie.notna()] = tendencia
            resultado_ciclo[serie.notna()] = ciclo
            return resultado_tendencia, resultado_ciclo
        except ImportError:
            return serie, pd.Series(0, index=serie.index)
    
    @staticmethod
    def savitzky_golay(serie: pd.Series, janela: int = 11, ordem: int = 3) -> pd.Series:
        """Filtro Savitzky-Golay."""
        from scipy.signal import savgol_filter
        if janela % 2 == 0:
            janela += 1
        valores_filtrados = savgol_filter(serie.fillna(method='ffill').fillna(method='bfill'), janela, ordem)
        return pd.Series(valores_filtrados, index=serie.index)

class Preprocessador:
    """Classe principal de pré-processamento."""
    
    def __init__(self, config: ConfiguracaoPreprocessamento = None):
        self.config = config or ConfiguracaoPreprocessamento()
        self.tratador_missing = TratadorMissing()
        self.detector_outliers = DetectorOutliers()
        self.transformador = TransformadorSeries()
        self.suavizador = SuavizadorSeries()
        self.estatisticas_originais: Dict[str, Dict] = {}
    
    def processar(self, df: pd.DataFrame, variaveis_log: List[str] = None) -> pd.DataFrame:
        """Pipeline completo de pré-processamento."""
        print("=" * 60)
        print("INICIANDO PRÉ-PROCESSAMENTO")
        print("=" * 60)
        
        df_processado = df.copy()
        
        # Salvar estatísticas originais
        print("\n1. Salvando estatísticas originais...")
        for coluna in df_processado.columns:
            self.estatisticas_originais[coluna] = {
                'media': df_processado[coluna].mean(),
                'std': df_processado[coluna].std(),
                'min': df_processado[coluna].min(),
                'max': df_processado[coluna].max()
            }
        
        # Remover colunas com excesso de missing
        print("\n2. Verificando valores faltantes...")
        print(f"   Missing antes: {df_processado.isnull().sum().sum()}")
        df_processado = self.tratador_missing.remover_colunas_excesso_missing(
            df_processado, self.config.max_missing_ratio
        )
        
        # Interpolar missing restantes
        print("\n3. Interpolando valores faltantes...")
        df_processado = self.tratador_missing.interpolar(
            df_processado, self.config.metodo_interpolacao
        )
        df_processado = self.tratador_missing.preencher_forward(df_processado)
        df_processado = self.tratador_missing.preencher_backward(df_processado)
        print(f"   Missing depois: {df_processado.isnull().sum().sum()}")
        
        # Detectar e tratar outliers
        if self.config.detectar_outliers:
            print("\n4. Tratando outliers...")
            for coluna in df_processado.columns:
                if df_processado[coluna].dtype in [np.float64, np.int64]:
                    if self.config.metodo_outliers == "iqr":
                        mascara = self.detector_outliers.detectar_iqr(
                            df_processado[coluna], self.config.limiar_outliers
                        )
                    else:
                        mascara = self.detector_outliers.detectar_zscore(
                            df_processado[coluna], self.config.limiar_outliers
                        )
                    
                    n_outliers = mascara.sum()
                    if n_outliers > 0:
                        print(f"   {coluna}: {n_outliers} outliers tratados")
                        df_processado[coluna] = self.detector_outliers.tratar_outliers(
                            df_processado[coluna], mascara, "winsorize"
                        )
        
        # Suavização opcional
        if self.config.suavizar_serie:
            print("\n5. Suavizando séries...")
            for coluna in df_processado.columns:
                df_processado[coluna] = self.suavizador.media_movel(
                    df_processado[coluna], self.config.janela_suavizacao
                )
        
        # Remover linhas com NaN restantes
        print("\n6. Removendo linhas incompletas...")
        linhas_antes = len(df_processado)
        df_processado = df_processado.dropna()
        linhas_removidas = linhas_antes - len(df_processado)
        print(f"   {linhas_removidas} linhas removidas")
        
        print("\n" + "=" * 60)
        print(f"PRÉ-PROCESSAMENTO CONCLUÍDO: {len(df_processado)} observações, {len(df_processado.columns)} variáveis")
        print("=" * 60)
        
        return df_processado

if __name__ == "__main__":
    np.random.seed(42)
    datas = pd.date_range("2020-01-01", periods=500, freq='B')
    
    df = pd.DataFrame({
        'ptax': np.random.randn(500).cumsum() + 5.0,
        'selic': np.random.randn(500) * 0.5 + 10,
        'ipca': np.random.randn(500) * 0.2 + 4,
    }, index=datas)
    
    # Inserir missing e outliers
    df.iloc[50:55, 0] = np.nan
    df.iloc[100, 1] = 50  # outlier
    
    preprocessador = Preprocessador()
    df_processado = preprocessador.processar(df)
    
    print("\nDados processados:")
    print(df_processado.describe())
