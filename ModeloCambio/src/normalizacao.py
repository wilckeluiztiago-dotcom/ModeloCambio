#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo 12: Normalização e Escalonamento
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from scipy import stats

@dataclass
class ParametrosNormalizacao:
    """Parâmetros salvos de normalização para reversão."""
    tipo: str
    parametros: Dict[str, float]
    coluna: str

class NormalizadorBase(ABC):
    """Classe abstrata para normalizadores."""
    
    @abstractmethod
    def ajustar(self, dados: np.ndarray) -> None:
        pass
    
    @abstractmethod
    def transformar(self, dados: np.ndarray) -> np.ndarray:
        pass
    
    @abstractmethod
    def inverter(self, dados: np.ndarray) -> np.ndarray:
        pass
    
    def ajustar_transformar(self, dados: np.ndarray) -> np.ndarray:
        self.ajustar(dados)
        return self.transformar(dados)

class NormalizadorZScore(NormalizadorBase):
    """Normalização Z-Score (padronização)."""
    
    def __init__(self):
        self.media: float = 0.0
        self.std: float = 1.0
    
    def ajustar(self, dados: np.ndarray) -> None:
        self.media = np.nanmean(dados)
        self.std = np.nanstd(dados)
        if self.std == 0:
            self.std = 1.0
    
    def transformar(self, dados: np.ndarray) -> np.ndarray:
        return (dados - self.media) / self.std
    
    def inverter(self, dados: np.ndarray) -> np.ndarray:
        return dados * self.std + self.media
    
    def obter_parametros(self) -> ParametrosNormalizacao:
        return ParametrosNormalizacao(
            tipo="zscore",
            parametros={"media": self.media, "std": self.std},
            coluna=""
        )

class NormalizadorMinMax(NormalizadorBase):
    """Normalização Min-Max para intervalo [0, 1] ou customizado."""
    
    def __init__(self, intervalo: Tuple[float, float] = (0.0, 1.0)):
        self.intervalo = intervalo
        self.minimo: float = 0.0
        self.maximo: float = 1.0
    
    def ajustar(self, dados: np.ndarray) -> None:
        self.minimo = np.nanmin(dados)
        self.maximo = np.nanmax(dados)
        if self.maximo == self.minimo:
            self.maximo = self.minimo + 1.0
    
    def transformar(self, dados: np.ndarray) -> np.ndarray:
        escala = (dados - self.minimo) / (self.maximo - self.minimo)
        return escala * (self.intervalo[1] - self.intervalo[0]) + self.intervalo[0]
    
    def inverter(self, dados: np.ndarray) -> np.ndarray:
        escala = (dados - self.intervalo[0]) / (self.intervalo[1] - self.intervalo[0])
        return escala * (self.maximo - self.minimo) + self.minimo
    
    def obter_parametros(self) -> ParametrosNormalizacao:
        return ParametrosNormalizacao(
            tipo="minmax",
            parametros={"minimo": self.minimo, "maximo": self.maximo},
            coluna=""
        )

class NormalizadorRobusto(NormalizadorBase):
    """Normalização robusta usando mediana e IQR."""
    
    def __init__(self):
        self.mediana: float = 0.0
        self.iqr: float = 1.0
    
    def ajustar(self, dados: np.ndarray) -> None:
        dados_limpos = dados[~np.isnan(dados)]
        self.mediana = np.median(dados_limpos)
        q1 = np.percentile(dados_limpos, 25)
        q3 = np.percentile(dados_limpos, 75)
        self.iqr = q3 - q1
        if self.iqr == 0:
            self.iqr = 1.0
    
    def transformar(self, dados: np.ndarray) -> np.ndarray:
        return (dados - self.mediana) / self.iqr
    
    def inverter(self, dados: np.ndarray) -> np.ndarray:
        return dados * self.iqr + self.mediana

class NormalizadorLog(NormalizadorBase):
    """Transformação logarítmica."""
    
    def __init__(self, offset: float = 1e-10):
        self.offset = offset
        self.minimo_original: float = 0.0
    
    def ajustar(self, dados: np.ndarray) -> None:
        self.minimo_original = np.nanmin(dados)
        if self.minimo_original <= 0:
            self.offset = abs(self.minimo_original) + 1.0
    
    def transformar(self, dados: np.ndarray) -> np.ndarray:
        return np.log(dados + self.offset)
    
    def inverter(self, dados: np.ndarray) -> np.ndarray:
        return np.exp(dados) - self.offset

class NormalizadorBoxCox(NormalizadorBase):
    """Transformação Box-Cox."""
    
    def __init__(self):
        self.lambda_param: float = 1.0
        self.shift: float = 0.0
    
    def ajustar(self, dados: np.ndarray) -> None:
        dados_limpos = dados[~np.isnan(dados)]
        minimo = np.min(dados_limpos)
        
        if minimo <= 0:
            self.shift = abs(minimo) + 1.0
        else:
            self.shift = 0.0
        
        dados_positivos = dados_limpos + self.shift
        _, self.lambda_param = stats.boxcox(dados_positivos)
    
    def transformar(self, dados: np.ndarray) -> np.ndarray:
        dados_positivos = dados + self.shift
        if self.lambda_param == 0:
            return np.log(dados_positivos)
        else:
            return (np.power(dados_positivos, self.lambda_param) - 1) / self.lambda_param
    
    def inverter(self, dados: np.ndarray) -> np.ndarray:
        if self.lambda_param == 0:
            invertido = np.exp(dados)
        else:
            invertido = np.power(self.lambda_param * dados + 1, 1 / self.lambda_param)
        return invertido - self.shift

class NormalizadorDiferenciacao(NormalizadorBase):
    """Diferenciação para estacionariedade."""
    
    def __init__(self, ordem: int = 1):
        self.ordem = ordem
        self.valores_iniciais: np.ndarray = np.array([])
    
    def ajustar(self, dados: np.ndarray) -> None:
        self.valores_iniciais = dados[:self.ordem].copy()
    
    def transformar(self, dados: np.ndarray) -> np.ndarray:
        resultado = dados.copy()
        for _ in range(self.ordem):
            resultado = np.diff(resultado)
        return resultado
    
    def inverter(self, dados: np.ndarray) -> np.ndarray:
        resultado = dados.copy()
        for i in range(self.ordem - 1, -1, -1):
            resultado = np.concatenate([[self.valores_iniciais[i]], resultado])
            resultado = np.cumsum(resultado)
        return resultado

class GerenciadorNormalizacao:
    """Gerenciador de normalização para múltiplas colunas."""
    
    TIPOS = {
        "zscore": NormalizadorZScore,
        "minmax": NormalizadorMinMax,
        "robusto": NormalizadorRobusto,
        "log": NormalizadorLog,
        "boxcox": NormalizadorBoxCox,
        "diff": NormalizadorDiferenciacao,
    }
    
    def __init__(self):
        self.normalizadores: Dict[str, NormalizadorBase] = {}
        self.configuracao: Dict[str, str] = {}
    
    def ajustar(self, df: pd.DataFrame, configuracao: Dict[str, str] = None) -> None:
        """Ajusta normalizadores para cada coluna."""
        if configuracao is None:
            configuracao = {col: "zscore" for col in df.columns}
        
        self.configuracao = configuracao
        
        for coluna, tipo in configuracao.items():
            if coluna in df.columns and tipo in self.TIPOS:
                normalizador = self.TIPOS[tipo]()
                normalizador.ajustar(df[coluna].values)
                self.normalizadores[coluna] = normalizador
    
    def transformar(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transforma DataFrame."""
        resultado = df.copy()
        for coluna, normalizador in self.normalizadores.items():
            if coluna in resultado.columns:
                resultado[coluna] = normalizador.transformar(resultado[coluna].values)
        return resultado
    
    def inverter(self, df: pd.DataFrame) -> pd.DataFrame:
        """Inverte transformação."""
        resultado = df.copy()
        for coluna, normalizador in self.normalizadores.items():
            if coluna in resultado.columns:
                resultado[coluna] = normalizador.inverter(resultado[coluna].values)
        return resultado
    
    def ajustar_transformar(self, df: pd.DataFrame, configuracao: Dict[str, str] = None) -> pd.DataFrame:
        """Ajusta e transforma em uma operação."""
        self.ajustar(df, configuracao)
        return self.transformar(df)
    
    def inverter_coluna(self, valores: np.ndarray, coluna: str) -> np.ndarray:
        """Inverte transformação de uma coluna específica."""
        if coluna in self.normalizadores:
            return self.normalizadores[coluna].inverter(valores)
        return valores

def normalizar_para_modelo(df: pd.DataFrame, variavel_alvo: str,
                           tipo_alvo: str = "log",
                           tipo_features: str = "zscore") -> Tuple[pd.DataFrame, GerenciadorNormalizacao]:
    """Normaliza dados para entrada em modelo."""
    config = {}
    for coluna in df.columns:
        if coluna == variavel_alvo:
            config[coluna] = tipo_alvo
        else:
            config[coluna] = tipo_features
    
    gerenciador = GerenciadorNormalizacao()
    df_normalizado = gerenciador.ajustar_transformar(df, config)
    
    return df_normalizado, gerenciador

if __name__ == "__main__":
    np.random.seed(42)
    df = pd.DataFrame({
        'ptax': np.random.randn(100).cumsum() + 5.0,
        'selic': np.random.randn(100) * 0.5 + 10,
        'ipca': np.random.randn(100) * 0.2 + 4,
    })
    
    print("Dados originais:")
    print(df.describe())
    
    df_norm, gerenciador = normalizar_para_modelo(df, 'ptax')
    
    print("\nDados normalizados:")
    print(df_norm.describe())
    
    df_invertido = gerenciador.inverter(df_norm)
    print("\nDados invertidos (devem ser iguais aos originais):")
    print(df_invertido.describe())
