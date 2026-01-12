#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo 27: Métricas de Avaliação
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from scipy import stats

@dataclass
class MetricasPrevisao:
    mse: float
    rmse: float
    mae: float
    mape: float
    smape: float
    mase: float
    r2: float
    direcao: float
    theil_u: float

class CalculadorMetricas:
    """Calculador de métricas de previsão."""
    
    @staticmethod
    def mse(y_real: np.ndarray, y_pred: np.ndarray) -> float:
        """Mean Squared Error."""
        return float(np.mean((y_real - y_pred) ** 2))
    
    @staticmethod
    def rmse(y_real: np.ndarray, y_pred: np.ndarray) -> float:
        """Root Mean Squared Error."""
        return float(np.sqrt(np.mean((y_real - y_pred) ** 2)))
    
    @staticmethod
    def mae(y_real: np.ndarray, y_pred: np.ndarray) -> float:
        """Mean Absolute Error."""
        return float(np.mean(np.abs(y_real - y_pred)))
    
    @staticmethod
    def mape(y_real: np.ndarray, y_pred: np.ndarray) -> float:
        """Mean Absolute Percentage Error."""
        mask = y_real != 0
        if not np.any(mask):
            return np.inf
        return float(np.mean(np.abs((y_real[mask] - y_pred[mask]) / y_real[mask])) * 100)
    
    @staticmethod
    def smape(y_real: np.ndarray, y_pred: np.ndarray) -> float:
        """Symmetric Mean Absolute Percentage Error."""
        denominador = np.abs(y_real) + np.abs(y_pred)
        mask = denominador != 0
        if not np.any(mask):
            return np.inf
        return float(np.mean(2 * np.abs(y_real[mask] - y_pred[mask]) / denominador[mask]) * 100)
    
    @staticmethod
    def mase(y_real: np.ndarray, y_pred: np.ndarray, y_treino: np.ndarray = None) -> float:
        """Mean Absolute Scaled Error."""
        mae_pred = np.mean(np.abs(y_real - y_pred))
        
        if y_treino is not None:
            mae_naive = np.mean(np.abs(np.diff(y_treino)))
        else:
            mae_naive = np.mean(np.abs(np.diff(y_real)))
        
        return float(mae_pred / mae_naive) if mae_naive > 0 else np.inf
    
    @staticmethod
    def r2(y_real: np.ndarray, y_pred: np.ndarray) -> float:
        """Coeficiente de Determinação R²."""
        ss_res = np.sum((y_real - y_pred) ** 2)
        ss_tot = np.sum((y_real - np.mean(y_real)) ** 2)
        return float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    
    @staticmethod
    def r2_ajustado(y_real: np.ndarray, y_pred: np.ndarray, n_params: int) -> float:
        """R² Ajustado."""
        n = len(y_real)
        r2 = CalculadorMetricas.r2(y_real, y_pred)
        return float(1 - (1 - r2) * (n - 1) / (n - n_params - 1))
    
    @staticmethod
    def direcao_acerto(y_real: np.ndarray, y_pred: np.ndarray) -> float:
        """Taxa de acerto da direção do movimento."""
        if len(y_real) < 2:
            return 0.5
        
        dir_real = np.sign(np.diff(y_real))
        dir_pred = np.sign(np.diff(y_pred))
        
        return float(np.mean(dir_real == dir_pred))
    
    @staticmethod
    def theil_u(y_real: np.ndarray, y_pred: np.ndarray) -> float:
        """Coeficiente U de Theil."""
        numerador = np.sqrt(np.mean((y_real - y_pred) ** 2))
        denominador = np.sqrt(np.mean(y_real ** 2)) + np.sqrt(np.mean(y_pred ** 2))
        return float(numerador / denominador) if denominador > 0 else np.inf
    
    @staticmethod
    def ic_cobertura(y_real: np.ndarray, inferior: np.ndarray, superior: np.ndarray) -> float:
        """Taxa de cobertura do intervalo de confiança."""
        dentro = (y_real >= inferior) & (y_real <= superior)
        return float(np.mean(dentro))
    
    @staticmethod
    def ic_largura_media(inferior: np.ndarray, superior: np.ndarray) -> float:
        """Largura média do intervalo de confiança."""
        return float(np.mean(superior - inferior))
    
    @classmethod
    def calcular_todas(cls, y_real: np.ndarray, y_pred: np.ndarray,
                       y_treino: np.ndarray = None) -> MetricasPrevisao:
        """Calcula todas as métricas."""
        return MetricasPrevisao(
            mse=cls.mse(y_real, y_pred),
            rmse=cls.rmse(y_real, y_pred),
            mae=cls.mae(y_real, y_pred),
            mape=cls.mape(y_real, y_pred),
            smape=cls.smape(y_real, y_pred),
            mase=cls.mase(y_real, y_pred, y_treino),
            r2=cls.r2(y_real, y_pred),
            direcao=cls.direcao_acerto(y_real, y_pred),
            theil_u=cls.theil_u(y_real, y_pred)
        )

class TesteDieboldMariano:
    """Teste de igualdade de acurácia de previsão."""
    
    @staticmethod
    def testar(e1: np.ndarray, e2: np.ndarray, h: int = 1,
               funcao_perda: str = 'quadratica') -> Dict:
        """
        H0: Ambos modelos têm mesma acurácia de previsão.
        """
        if funcao_perda == 'quadratica':
            d = e1**2 - e2**2
        else:  # absoluta
            d = np.abs(e1) - np.abs(e2)
        
        n = len(d)
        d_bar = np.mean(d)
        
        # Variância HAC (Newey-West)
        gamma_0 = np.var(d, ddof=1)
        var_hat = gamma_0
        
        for j in range(1, h):
            weight = 1 - j / h
            gamma_j = np.cov(d[j:], d[:-j])[0, 1]
            var_hat += 2 * weight * gamma_j
        
        var_hat = max(var_hat, 1e-10)
        
        dm_stat = d_bar / np.sqrt(var_hat / n)
        p_valor = 2 * (1 - stats.norm.cdf(np.abs(dm_stat)))
        
        return {
            'estatistica': float(dm_stat),
            'p_valor': float(p_valor),
            'diferenca_media': float(d_bar),
            'modelo1_melhor': d_bar < 0,
            'significativo_5pct': p_valor < 0.05
        }

class AnalisadorErros:
    """Análise detalhada dos erros de previsão."""
    
    def __init__(self, y_real: np.ndarray, y_pred: np.ndarray):
        self.y_real = y_real
        self.y_pred = y_pred
        self.erros = y_real - y_pred
    
    def estatisticas_descritivas(self) -> Dict:
        """Estatísticas descritivas dos erros."""
        return {
            'media': float(np.mean(self.erros)),
            'mediana': float(np.median(self.erros)),
            'std': float(np.std(self.erros, ddof=1)),
            'min': float(np.min(self.erros)),
            'max': float(np.max(self.erros)),
            'assimetria': float(stats.skew(self.erros)),
            'curtose': float(stats.kurtosis(self.erros))
        }
    
    def teste_vies(self) -> Dict:
        """Testa se há viés sistemático (média != 0)."""
        stat, p_valor = stats.ttest_1samp(self.erros, 0)
        return {
            'estatistica_t': float(stat),
            'p_valor': float(p_valor),
            'tem_vies': p_valor < 0.05,
            'media_erro': float(np.mean(self.erros))
        }
    
    def teste_autocorrelacao(self, lags: int = 10) -> Dict:
        """Testa autocorrelação nos erros (Ljung-Box)."""
        n = len(self.erros)
        acf = np.correlate(self.erros, self.erros, mode='full')[n-1:n+lags]
        acf = acf / acf[0]
        
        q_stat = n * (n + 2) * np.sum(acf[1:]**2 / (n - np.arange(1, lags + 1)))
        p_valor = 1 - stats.chi2.cdf(q_stat, lags)
        
        return {
            'estatistica_q': float(q_stat),
            'p_valor': float(p_valor),
            'tem_autocorrelacao': p_valor < 0.05
        }
    
    def erro_por_horizonte(self, horizontes: np.ndarray) -> pd.DataFrame:
        """Calcula erro por horizonte de previsão."""
        dados = []
        for h in np.unique(horizontes):
            mask = horizontes == h
            if np.sum(mask) > 0:
                dados.append({
                    'horizonte': h,
                    'mae': np.mean(np.abs(self.erros[mask])),
                    'rmse': np.sqrt(np.mean(self.erros[mask]**2)),
                    'n_obs': np.sum(mask)
                })
        return pd.DataFrame(dados)

if __name__ == "__main__":
    np.random.seed(42)
    n = 100
    y_real = np.cumsum(np.random.randn(n)) + 5
    y_pred = y_real + np.random.randn(n) * 0.5
    
    # Calcular métricas
    calc = CalculadorMetricas()
    metricas = calc.calcular_todas(y_real, y_pred)
    
    print("Métricas de Previsão:")
    print(f"  RMSE: {metricas.rmse:.4f}")
    print(f"  MAE: {metricas.mae:.4f}")
    print(f"  MAPE: {metricas.mape:.2f}%")
    print(f"  R²: {metricas.r2:.4f}")
    print(f"  Direção: {metricas.direcao:.2%}")
    print(f"  Theil U: {metricas.theil_u:.4f}")
    
    # Análise de erros
    analisador = AnalisadorErros(y_real, y_pred)
    print("\nEstatísticas dos erros:")
    print(analisador.estatisticas_descritivas())
    
    # Teste Diebold-Mariano
    y_pred2 = y_real + np.random.randn(n) * 0.8
    e1 = y_real - y_pred
    e2 = y_real - y_pred2
    
    dm = TesteDieboldMariano.testar(e1, e2)
    print(f"\nTeste Diebold-Mariano:")
    print(f"  Estatística: {dm['estatistica']:.4f}")
    print(f"  P-valor: {dm['p_valor']:.4f}")
    print(f"  Modelo 1 melhor: {dm['modelo1_melhor']}")
