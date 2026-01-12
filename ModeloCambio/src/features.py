#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo 11: Engenharia de Features
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field

@dataclass
class ConfiguracaoFeatures:
    """Configuração de engenharia de features."""
    criar_lags: bool = True
    lags_padrao: List[int] = field(default_factory=lambda: [1, 2, 3, 5, 10, 21])
    criar_medias_moveis: bool = True
    janelas_mm: List[int] = field(default_factory=lambda: [5, 10, 21, 63])
    criar_volatilidade: bool = True
    criar_momentum: bool = True
    criar_features_tempo: bool = True
    criar_diferencas: bool = True

class GeradorFeaturesTemporais:
    """Gera features temporais (calendário)."""
    
    @staticmethod
    def criar_features_data(df: pd.DataFrame) -> pd.DataFrame:
        """Cria features baseadas em data."""
        resultado = df.copy()
        indice = pd.DatetimeIndex(df.index)
        
        resultado['dia_semana'] = indice.dayofweek
        resultado['dia_mes'] = indice.day
        resultado['mes'] = indice.month
        resultado['trimestre'] = indice.quarter
        resultado['ano'] = indice.year
        resultado['dia_ano'] = indice.dayofyear
        resultado['semana_ano'] = indice.isocalendar().week.values
        resultado['inicio_mes'] = (indice.day <= 5).astype(int)
        resultado['fim_mes'] = (indice.day >= 25).astype(int)
        resultado['segunda'] = (indice.dayofweek == 0).astype(int)
        resultado['sexta'] = (indice.dayofweek == 4).astype(int)
        
        # Features cíclicas
        resultado['mes_sin'] = np.sin(2 * np.pi * indice.month / 12)
        resultado['mes_cos'] = np.cos(2 * np.pi * indice.month / 12)
        resultado['dia_semana_sin'] = np.sin(2 * np.pi * indice.dayofweek / 5)
        resultado['dia_semana_cos'] = np.cos(2 * np.pi * indice.dayofweek / 5)
        
        return resultado

class GeradorFeaturesLags:
    """Gera features de lags."""
    
    @staticmethod
    def criar_lags(serie: pd.Series, lags: List[int], prefixo: str = None) -> pd.DataFrame:
        """Cria colunas de lags."""
        prefixo = prefixo or serie.name
        resultado = pd.DataFrame(index=serie.index)
        for lag in lags:
            resultado[f'{prefixo}_lag{lag}'] = serie.shift(lag)
        return resultado
    
    @staticmethod
    def criar_lags_multiplas(df: pd.DataFrame, colunas: List[str], 
                             lags: List[int]) -> pd.DataFrame:
        """Cria lags para múltiplas colunas."""
        resultado = df.copy()
        for coluna in colunas:
            lags_df = GeradorFeaturesLags.criar_lags(df[coluna], lags, coluna)
            resultado = pd.concat([resultado, lags_df], axis=1)
        return resultado

class GeradorFeaturesMoveis:
    """Gera features de média e desvio móvel."""
    
    @staticmethod
    def criar_medias_moveis(serie: pd.Series, janelas: List[int], 
                            prefixo: str = None) -> pd.DataFrame:
        """Cria médias móveis."""
        prefixo = prefixo or serie.name
        resultado = pd.DataFrame(index=serie.index)
        for janela in janelas:
            resultado[f'{prefixo}_mm{janela}'] = serie.rolling(window=janela).mean()
            resultado[f'{prefixo}_mm{janela}_dist'] = (serie - resultado[f'{prefixo}_mm{janela}']) / resultado[f'{prefixo}_mm{janela}']
        return resultado
    
    @staticmethod
    def criar_volatilidade(serie: pd.Series, janelas: List[int],
                           prefixo: str = None) -> pd.DataFrame:
        """Cria volatilidade móvel (desvio padrão)."""
        prefixo = prefixo or serie.name
        resultado = pd.DataFrame(index=serie.index)
        for janela in janelas:
            resultado[f'{prefixo}_vol{janela}'] = serie.rolling(window=janela).std()
            resultado[f'{prefixo}_vol{janela}_anual'] = resultado[f'{prefixo}_vol{janela}'] * np.sqrt(252)
        return resultado
    
    @staticmethod
    def criar_bandas_bollinger(serie: pd.Series, janela: int = 21, 
                               num_std: float = 2.0, prefixo: str = None) -> pd.DataFrame:
        """Cria Bandas de Bollinger."""
        prefixo = prefixo or serie.name
        mm = serie.rolling(window=janela).mean()
        std = serie.rolling(window=janela).std()
        
        resultado = pd.DataFrame(index=serie.index)
        resultado[f'{prefixo}_bb_media'] = mm
        resultado[f'{prefixo}_bb_superior'] = mm + num_std * std
        resultado[f'{prefixo}_bb_inferior'] = mm - num_std * std
        resultado[f'{prefixo}_bb_largura'] = (resultado[f'{prefixo}_bb_superior'] - resultado[f'{prefixo}_bb_inferior']) / mm
        resultado[f'{prefixo}_bb_posicao'] = (serie - mm) / (num_std * std)
        
        return resultado

class GeradorFeaturesMomentum:
    """Gera features de momentum/tendência."""
    
    @staticmethod
    def criar_retornos(serie: pd.Series, periodos: List[int],
                       prefixo: str = None) -> pd.DataFrame:
        """Cria retornos de vários períodos."""
        prefixo = prefixo or serie.name
        resultado = pd.DataFrame(index=serie.index)
        for periodo in periodos:
            resultado[f'{prefixo}_ret{periodo}'] = serie.pct_change(periodo)
            resultado[f'{prefixo}_logret{periodo}'] = np.log(serie / serie.shift(periodo))
        return resultado
    
    @staticmethod
    def criar_rsi(serie: pd.Series, janela: int = 14, prefixo: str = None) -> pd.Series:
        """Calcula RSI (Relative Strength Index)."""
        prefixo = prefixo or serie.name
        delta = serie.diff()
        ganhos = delta.clip(lower=0)
        perdas = -delta.clip(upper=0)
        
        media_ganhos = ganhos.rolling(window=janela).mean()
        media_perdas = perdas.rolling(window=janela).mean()
        
        rs = media_ganhos / media_perdas.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        
        return rsi.rename(f'{prefixo}_rsi{janela}')
    
    @staticmethod
    def criar_macd(serie: pd.Series, rapida: int = 12, lenta: int = 26, 
                   sinal: int = 9, prefixo: str = None) -> pd.DataFrame:
        """Calcula MACD."""
        prefixo = prefixo or serie.name
        mm_rapida = serie.ewm(span=rapida, adjust=False).mean()
        mm_lenta = serie.ewm(span=lenta, adjust=False).mean()
        
        macd = mm_rapida - mm_lenta
        linha_sinal = macd.ewm(span=sinal, adjust=False).mean()
        histograma = macd - linha_sinal
        
        resultado = pd.DataFrame(index=serie.index)
        resultado[f'{prefixo}_macd'] = macd
        resultado[f'{prefixo}_macd_sinal'] = linha_sinal
        resultado[f'{prefixo}_macd_hist'] = histograma
        
        return resultado
    
    @staticmethod
    def criar_momentum(serie: pd.Series, periodos: List[int], 
                       prefixo: str = None) -> pd.DataFrame:
        """Calcula momentum."""
        prefixo = prefixo or serie.name
        resultado = pd.DataFrame(index=serie.index)
        for periodo in periodos:
            resultado[f'{prefixo}_mom{periodo}'] = serie - serie.shift(periodo)
            resultado[f'{prefixo}_roc{periodo}'] = (serie / serie.shift(periodo) - 1) * 100
        return resultado

class GeradorFeaturesDiferenciais:
    """Gera features de diferenças e spreads."""
    
    @staticmethod
    def criar_diferencas(df: pd.DataFrame, pares: List[Tuple[str, str]]) -> pd.DataFrame:
        """Cria diferenças entre pares de variáveis."""
        resultado = pd.DataFrame(index=df.index)
        for col1, col2 in pares:
            if col1 in df.columns and col2 in df.columns:
                resultado[f'diff_{col1}_{col2}'] = df[col1] - df[col2]
                if (df[col2] != 0).all():
                    resultado[f'ratio_{col1}_{col2}'] = df[col1] / df[col2]
        return resultado
    
    @staticmethod
    def criar_spread_juros(df: pd.DataFrame, col_brasil: str = 'selic',
                           col_eua: str = 'fed_funds') -> pd.DataFrame:
        """Cria spread de juros Brasil-EUA."""
        resultado = pd.DataFrame(index=df.index)
        if col_brasil in df.columns and col_eua in df.columns:
            resultado['spread_juros'] = df[col_brasil] - df[col_eua]
            resultado['spread_juros_real'] = resultado['spread_juros']
        return resultado

class EngenheiroFeatures:
    """Classe principal de engenharia de features."""
    
    def __init__(self, config: ConfiguracaoFeatures = None):
        self.config = config or ConfiguracaoFeatures()
        self.gerador_temporal = GeradorFeaturesTemporais()
        self.gerador_lags = GeradorFeaturesLags()
        self.gerador_moveis = GeradorFeaturesMoveis()
        self.gerador_momentum = GeradorFeaturesMomentum()
        self.gerador_diferenciais = GeradorFeaturesDiferenciais()
        self.features_criadas: List[str] = []
    
    def criar_features(self, df: pd.DataFrame, variavel_alvo: str = 'ptax_media') -> pd.DataFrame:
        """Cria todas as features."""
        print("=" * 60)
        print("CRIANDO FEATURES")
        print("=" * 60)
        
        resultado = df.copy()
        colunas_iniciais = set(resultado.columns)
        
        # Features temporais
        if self.config.criar_features_tempo:
            print("\n1. Features temporais...")
            resultado = self.gerador_temporal.criar_features_data(resultado)
        
        # Lags para variável alvo
        if self.config.criar_lags and variavel_alvo in resultado.columns:
            print("\n2. Features de lag...")
            lags_df = self.gerador_lags.criar_lags(
                resultado[variavel_alvo], self.config.lags_padrao, variavel_alvo
            )
            resultado = pd.concat([resultado, lags_df], axis=1)
        
        # Médias móveis e volatilidade
        if self.config.criar_medias_moveis and variavel_alvo in resultado.columns:
            print("\n3. Médias móveis...")
            mm_df = self.gerador_moveis.criar_medias_moveis(
                resultado[variavel_alvo], self.config.janelas_mm, variavel_alvo
            )
            resultado = pd.concat([resultado, mm_df], axis=1)
            
            bb_df = self.gerador_moveis.criar_bandas_bollinger(
                resultado[variavel_alvo], 21, 2.0, variavel_alvo
            )
            resultado = pd.concat([resultado, bb_df], axis=1)
        
        if self.config.criar_volatilidade and variavel_alvo in resultado.columns:
            print("\n4. Volatilidade...")
            vol_df = self.gerador_moveis.criar_volatilidade(
                resultado[variavel_alvo], self.config.janelas_mm, variavel_alvo
            )
            resultado = pd.concat([resultado, vol_df], axis=1)
        
        # Momentum
        if self.config.criar_momentum and variavel_alvo in resultado.columns:
            print("\n5. Indicadores de momentum...")
            ret_df = self.gerador_momentum.criar_retornos(
                resultado[variavel_alvo], [1, 5, 21], variavel_alvo
            )
            resultado = pd.concat([resultado, ret_df], axis=1)
            
            resultado[f'{variavel_alvo}_rsi'] = self.gerador_momentum.criar_rsi(
                resultado[variavel_alvo], 14, variavel_alvo
            )
            
            macd_df = self.gerador_momentum.criar_macd(
                resultado[variavel_alvo], prefixo=variavel_alvo
            )
            resultado = pd.concat([resultado, macd_df], axis=1)
        
        # Diferencas
        if self.config.criar_diferencas:
            print("\n6. Features diferenciais...")
            spread_df = self.gerador_diferenciais.criar_spread_juros(resultado)
            resultado = pd.concat([resultado, spread_df], axis=1)
        
        self.features_criadas = list(set(resultado.columns) - colunas_iniciais)
        
        print(f"\n{'=' * 60}")
        print(f"FEATURES CRIADAS: {len(self.features_criadas)} novas colunas")
        print(f"TOTAL COLUNAS: {len(resultado.columns)}")
        print("=" * 60)
        
        return resultado

if __name__ == "__main__":
    np.random.seed(42)
    datas = pd.date_range("2020-01-01", periods=500, freq='B')
    df = pd.DataFrame({
        'ptax_media': np.random.randn(500).cumsum() + 5.0,
        'selic': np.random.randn(500) * 0.5 + 10,
    }, index=datas)
    
    engenheiro = EngenheiroFeatures()
    df_features = engenheiro.criar_features(df, 'ptax_media')
    
    print("\nColunas criadas:")
    for col in engenheiro.features_criadas[:20]:
        print(f"  - {col}")
