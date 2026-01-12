#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo 13: Divisão de Dados
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Iterator, Generator
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto

class TipoDivisao(Enum):
    HOLDOUT = auto()
    TEMPORAL = auto()
    EXPANDING_WINDOW = auto()
    ROLLING_WINDOW = auto()
    K_FOLD_TEMPORAL = auto()
    WALK_FORWARD = auto()

@dataclass
class ConjuntoDivisao:
    """Resultado de uma divisão de dados."""
    X_treino: np.ndarray
    y_treino: np.ndarray
    X_validacao: Optional[np.ndarray]
    y_validacao: Optional[np.ndarray]
    X_teste: np.ndarray
    y_teste: np.ndarray
    indices_treino: np.ndarray
    indices_teste: np.ndarray
    datas_treino: Optional[np.ndarray] = None
    datas_teste: Optional[np.ndarray] = None

@dataclass
class ConfiguracaoDivisao:
    """Configuração de divisão."""
    proporcao_treino: float = 0.7
    proporcao_validacao: float = 0.15
    proporcao_teste: float = 0.15
    tamanho_janela_treino: int = 252
    tamanho_janela_teste: int = 21
    passo: int = 21
    gap: int = 0  # Gap entre treino e teste para evitar leakage

class DivisorBase:
    """Classe base para divisores."""
    
    def __init__(self, config: ConfiguracaoDivisao = None):
        self.config = config or ConfiguracaoDivisao()
    
    def dividir(self, X: np.ndarray, y: np.ndarray, 
                datas: np.ndarray = None) -> ConjuntoDivisao:
        raise NotImplementedError

class DivisorHoldout(DivisorBase):
    """Divisão holdout simples com respeito à ordem temporal."""
    
    def dividir(self, X: np.ndarray, y: np.ndarray,
                datas: np.ndarray = None) -> ConjuntoDivisao:
        n = len(y)
        n_treino = int(n * self.config.proporcao_treino)
        n_val = int(n * self.config.proporcao_validacao)
        
        X_treino = X[:n_treino]
        y_treino = y[:n_treino]
        
        if self.config.proporcao_validacao > 0:
            X_val = X[n_treino:n_treino + n_val]
            y_val = y[n_treino:n_treino + n_val]
            X_teste = X[n_treino + n_val:]
            y_teste = y[n_treino + n_val:]
        else:
            X_val, y_val = None, None
            X_teste = X[n_treino:]
            y_teste = y[n_treino:]
        
        return ConjuntoDivisao(
            X_treino=X_treino, y_treino=y_treino,
            X_validacao=X_val, y_validacao=y_val,
            X_teste=X_teste, y_teste=y_teste,
            indices_treino=np.arange(n_treino),
            indices_teste=np.arange(n_treino + (n_val if X_val is not None else 0), n),
            datas_treino=datas[:n_treino] if datas is not None else None,
            datas_teste=datas[n_treino + (n_val if X_val is not None else 0):] if datas is not None else None
        )

class DivisorExpandingWindow(DivisorBase):
    """Divisão com janela expansiva (walk-forward)."""
    
    def gerar_folds(self, X: np.ndarray, y: np.ndarray,
                    datas: np.ndarray = None) -> Generator[ConjuntoDivisao, None, None]:
        """Gera folds com janela expansiva."""
        n = len(y)
        inicio_teste = self.config.tamanho_janela_treino
        
        while inicio_teste + self.config.tamanho_janela_teste <= n:
            fim_treino = inicio_teste - self.config.gap
            fim_teste = inicio_teste + self.config.tamanho_janela_teste
            
            yield ConjuntoDivisao(
                X_treino=X[:fim_treino],
                y_treino=y[:fim_treino],
                X_validacao=None, y_validacao=None,
                X_teste=X[inicio_teste:fim_teste],
                y_teste=y[inicio_teste:fim_teste],
                indices_treino=np.arange(fim_treino),
                indices_teste=np.arange(inicio_teste, fim_teste),
                datas_treino=datas[:fim_treino] if datas is not None else None,
                datas_teste=datas[inicio_teste:fim_teste] if datas is not None else None
            )
            
            inicio_teste += self.config.passo
    
    def contar_folds(self, n: int) -> int:
        """Conta número de folds."""
        inicio = self.config.tamanho_janela_treino
        count = 0
        while inicio + self.config.tamanho_janela_teste <= n:
            count += 1
            inicio += self.config.passo
        return count

class DivisorRollingWindow(DivisorBase):
    """Divisão com janela deslizante de tamanho fixo."""
    
    def gerar_folds(self, X: np.ndarray, y: np.ndarray,
                    datas: np.ndarray = None) -> Generator[ConjuntoDivisao, None, None]:
        """Gera folds com janela deslizante."""
        n = len(y)
        
        for inicio_treino in range(0, n - self.config.tamanho_janela_treino - self.config.tamanho_janela_teste - self.config.gap + 1, self.config.passo):
            fim_treino = inicio_treino + self.config.tamanho_janela_treino
            inicio_teste = fim_treino + self.config.gap
            fim_teste = inicio_teste + self.config.tamanho_janela_teste
            
            if fim_teste > n:
                break
            
            yield ConjuntoDivisao(
                X_treino=X[inicio_treino:fim_treino],
                y_treino=y[inicio_treino:fim_treino],
                X_validacao=None, y_validacao=None,
                X_teste=X[inicio_teste:fim_teste],
                y_teste=y[inicio_teste:fim_teste],
                indices_treino=np.arange(inicio_treino, fim_treino),
                indices_teste=np.arange(inicio_teste, fim_teste),
                datas_treino=datas[inicio_treino:fim_treino] if datas is not None else None,
                datas_teste=datas[inicio_teste:fim_teste] if datas is not None else None
            )

class DivisorKFoldTemporal(DivisorBase):
    """K-Fold temporal (sem shuffle)."""
    
    def __init__(self, config: ConfiguracaoDivisao = None, n_folds: int = 5):
        super().__init__(config)
        self.n_folds = n_folds
    
    def gerar_folds(self, X: np.ndarray, y: np.ndarray,
                    datas: np.ndarray = None) -> Generator[ConjuntoDivisao, None, None]:
        """Gera K folds temporais."""
        n = len(y)
        fold_size = n // (self.n_folds + 1)
        
        for i in range(self.n_folds):
            fim_treino = fold_size * (i + 1)
            inicio_teste = fim_treino + self.config.gap
            fim_teste = min(fim_treino + fold_size, n)
            
            yield ConjuntoDivisao(
                X_treino=X[:fim_treino],
                y_treino=y[:fim_treino],
                X_validacao=None, y_validacao=None,
                X_teste=X[inicio_teste:fim_teste],
                y_teste=y[inicio_teste:fim_teste],
                indices_treino=np.arange(fim_treino),
                indices_teste=np.arange(inicio_teste, fim_teste),
                datas_treino=datas[:fim_treino] if datas is not None else None,
                datas_teste=datas[inicio_teste:fim_teste] if datas is not None else None
            )

class GerenciadorDivisao:
    """Gerenciador de divisão de dados."""
    
    DIVISORES = {
        TipoDivisao.HOLDOUT: DivisorHoldout,
        TipoDivisao.EXPANDING_WINDOW: DivisorExpandingWindow,
        TipoDivisao.ROLLING_WINDOW: DivisorRollingWindow,
        TipoDivisao.K_FOLD_TEMPORAL: DivisorKFoldTemporal,
    }
    
    def __init__(self, tipo: TipoDivisao = TipoDivisao.HOLDOUT,
                 config: ConfiguracaoDivisao = None):
        self.tipo = tipo
        self.config = config or ConfiguracaoDivisao()
        self.divisor = self.DIVISORES[tipo](self.config)
    
    def dividir_dataframe(self, df: pd.DataFrame, coluna_alvo: str,
                          colunas_features: List[str] = None) -> ConjuntoDivisao:
        """Divide DataFrame em conjuntos de treino/teste."""
        if colunas_features is None:
            colunas_features = [c for c in df.columns if c != coluna_alvo]
        
        X = df[colunas_features].values
        y = df[coluna_alvo].values
        datas = df.index.values if isinstance(df.index, pd.DatetimeIndex) else None
        
        if self.tipo == TipoDivisao.HOLDOUT:
            return self.divisor.dividir(X, y, datas)
        else:
            # Para outros tipos, retorna o primeiro fold
            return next(self.divisor.gerar_folds(X, y, datas))
    
    def gerar_folds_dataframe(self, df: pd.DataFrame, coluna_alvo: str,
                              colunas_features: List[str] = None) -> Generator[ConjuntoDivisao, None, None]:
        """Gera folds para validação cruzada temporal."""
        if colunas_features is None:
            colunas_features = [c for c in df.columns if c != coluna_alvo]
        
        X = df[colunas_features].values
        y = df[coluna_alvo].values
        datas = df.index.values if isinstance(df.index, pd.DatetimeIndex) else None
        
        if hasattr(self.divisor, 'gerar_folds'):
            yield from self.divisor.gerar_folds(X, y, datas)
        else:
            yield self.divisor.dividir(X, y, datas)

def criar_sequencias_lstm(X: np.ndarray, y: np.ndarray, 
                          tamanho_sequencia: int) -> Tuple[np.ndarray, np.ndarray]:
    """Cria sequências para LSTM."""
    n = len(y) - tamanho_sequencia + 1
    X_seq = np.zeros((n, tamanho_sequencia, X.shape[1]))
    y_seq = np.zeros(n)
    
    for i in range(n):
        X_seq[i] = X[i:i+tamanho_sequencia]
        y_seq[i] = y[i+tamanho_sequencia-1]
    
    return X_seq, y_seq

if __name__ == "__main__":
    np.random.seed(42)
    datas = pd.date_range("2020-01-01", periods=500, freq='B')
    df = pd.DataFrame({
        'feature1': np.random.randn(500),
        'feature2': np.random.randn(500),
        'target': np.random.randn(500).cumsum(),
    }, index=datas)
    
    print("Divisão Holdout:")
    gerenciador = GerenciadorDivisao(TipoDivisao.HOLDOUT)
    divisao = gerenciador.dividir_dataframe(df, 'target')
    print(f"  Treino: {len(divisao.y_treino)}, Teste: {len(divisao.y_teste)}")
    
    print("\nDivisão Expanding Window:")
    config = ConfiguracaoDivisao(tamanho_janela_treino=200, tamanho_janela_teste=21, passo=21)
    gerenciador = GerenciadorDivisao(TipoDivisao.EXPANDING_WINDOW, config)
    
    for i, fold in enumerate(gerenciador.gerar_folds_dataframe(df, 'target')):
        if i < 3:
            print(f"  Fold {i+1}: Treino={len(fold.y_treino)}, Teste={len(fold.y_teste)}")
