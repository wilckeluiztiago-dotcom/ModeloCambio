#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo 20: Modelo VAR (Vector Autoregression)
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026

Modelo VAR(p):
yₜ = c + A₁yₜ₋₁ + A₂yₜ₋₂ + ... + Aₚyₜ₋ₚ + εₜ

Onde:
- yₜ: vetor (k × 1) de variáveis endógenas
- Aᵢ: matrizes (k × k) de coeficientes
- εₜ: vetor de erros com E[εₜ] = 0 e Cov(εₜ) = Σ
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from scipy import stats
import warnings

@dataclass
class ParametrosVAR:
    coeficientes: List[np.ndarray]  # Lista de matrizes A_i
    constante: np.ndarray
    lags: int
    nomes: List[str]

@dataclass
class ResultadoVAR:
    parametros: ParametrosVAR
    residuos: np.ndarray
    valores_ajustados: np.ndarray
    sigma: np.ndarray
    aic: float
    bic: float
    log_verossimilhanca: float

@dataclass 
class PrevisaoVAR:
    valores: np.ndarray
    intervalo_inferior: np.ndarray
    intervalo_superior: np.ndarray
    nivel_confianca: float

class SeletorOrdemVAR:
    """Seleção de ordem do VAR."""
    
    def __init__(self, max_lags: int = 12, criterio: str = 'aic'):
        self.max_lags = max_lags
        self.criterio = criterio
    
    def selecionar(self, dados: np.ndarray) -> Tuple[int, Dict[str, List[float]]]:
        """Seleciona ordem ótima por critérios de informação."""
        criterios = {'aic': [], 'bic': [], 'hqic': [], 'fpe': []}
        n, k = dados.shape
        
        for p in range(1, self.max_lags + 1):
            try:
                modelo = ModeloVAR(lags=p)
                resultado = modelo.ajustar(dados)
                
                T = n - p
                
                criterios['aic'].append(resultado.aic)
                criterios['bic'].append(resultado.bic)
                
                # HQIC
                num_params = k * (k * p + 1)
                hqic = -2 * resultado.log_verossimilhanca + 2 * num_params * np.log(np.log(T))
                criterios['hqic'].append(hqic)
                
                # FPE
                det_sigma = np.linalg.det(resultado.sigma)
                fpe = det_sigma * ((T + k * p + 1) / (T - k * p - 1)) ** k
                criterios['fpe'].append(fpe)
            except:
                for key in criterios:
                    criterios[key].append(np.inf)
        
        melhor_lag = np.argmin(criterios[self.criterio]) + 1
        return melhor_lag, criterios

class ModeloVAR:
    """Modelo VAR(p)."""
    
    def __init__(self, lags: int = 1):
        self.lags = lags
        self.resultado: Optional[ResultadoVAR] = None
        self._modelo = None
        self._dados = None
        self._nomes = None
    
    def ajustar(self, dados: np.ndarray, nomes: List[str] = None) -> ResultadoVAR:
        """Ajusta modelo VAR."""
        self._dados = dados.copy()
        n, k = dados.shape
        self._nomes = nomes or [f"var_{i}" for i in range(k)]
        
        try:
            return self._ajustar_statsmodels(dados)
        except ImportError:
            return self._ajustar_manual(dados)
    
    def _ajustar_statsmodels(self, dados: np.ndarray) -> ResultadoVAR:
        """Ajusta usando statsmodels."""
        from statsmodels.tsa.api import VAR
        
        modelo = VAR(dados)
        resultado = modelo.fit(self.lags)
        
        self._modelo = resultado
        
        # Extrair coeficientes
        coefs = []
        k = dados.shape[1]
        for i in range(self.lags):
            coef = resultado.coefs[i]
            coefs.append(coef)
        
        params = ParametrosVAR(
            coeficientes=coefs,
            constante=resultado.intercept,
            lags=self.lags,
            nomes=self._nomes
        )
        
        self.resultado = ResultadoVAR(
            parametros=params,
            residuos=resultado.resid,
            valores_ajustados=resultado.fittedvalues,
            sigma=resultado.sigma_u,
            aic=resultado.aic,
            bic=resultado.bic,
            log_verossimilhanca=resultado.llf
        )
        
        return self.resultado
    
    def _ajustar_manual(self, dados: np.ndarray) -> ResultadoVAR:
        """Ajuste manual por OLS."""
        n, k = dados.shape
        p = self.lags
        T = n - p
        
        # Construir matrizes de regressão
        Y = dados[p:]  # (T × k)
        
        X_list = [np.ones((T, 1))]
        for lag in range(1, p + 1):
            X_list.append(dados[p - lag:n - lag])
        X = np.hstack(X_list)  # (T × (1 + k*p))
        
        # OLS: (X'X)^(-1) X'Y
        XtX_inv = np.linalg.inv(X.T @ X)
        B = XtX_inv @ X.T @ Y  # ((1 + k*p) × k)
        
        # Resíduos e covariância
        Y_hat = X @ B
        residuos = Y - Y_hat
        sigma = (residuos.T @ residuos) / (T - k * p - 1)
        
        # Extrair parâmetros
        constante = B[0]
        coefs = []
        for i in range(p):
            start = 1 + i * k
            end = 1 + (i + 1) * k
            coefs.append(B[start:end].T)
        
        # Critérios de informação
        det_sigma = np.linalg.det(sigma + np.eye(k) * 1e-10)
        log_lik = -0.5 * T * (k * np.log(2 * np.pi) + np.log(det_sigma) + k)
        num_params = k * (k * p + 1)
        
        aic = -2 * log_lik / T + 2 * num_params / T
        bic = -2 * log_lik / T + np.log(T) * num_params / T
        
        params = ParametrosVAR(
            coeficientes=coefs,
            constante=constante,
            lags=p,
            nomes=self._nomes
        )
        
        self.resultado = ResultadoVAR(
            parametros=params,
            residuos=residuos,
            valores_ajustados=Y_hat,
            sigma=sigma,
            aic=aic,
            bic=bic,
            log_verossimilhanca=log_lik
        )
        
        return self.resultado
    
    def prever(self, horizonte: int, nivel_confianca: float = 0.95) -> PrevisaoVAR:
        """Gera previsões."""
        if self._modelo is not None:
            forecast = self._modelo.forecast(self._dados[-self.lags:], steps=horizonte)
            
            std = np.sqrt(np.diag(self.resultado.sigma))
            z = stats.norm.ppf((1 + nivel_confianca) / 2)
            
            intervalo_inf = np.zeros_like(forecast)
            intervalo_sup = np.zeros_like(forecast)
            
            for h in range(horizonte):
                erro = z * std * np.sqrt(h + 1)
                intervalo_inf[h] = forecast[h] - erro
                intervalo_sup[h] = forecast[h] + erro
            
            return PrevisaoVAR(
                valores=forecast,
                intervalo_inferior=intervalo_inf,
                intervalo_superior=intervalo_sup,
                nivel_confianca=nivel_confianca
            )
        
        # Previsão manual
        dados = self._dados
        params = self.resultado.parametros
        k = dados.shape[1]
        
        previsoes = np.zeros((horizonte, k))
        ultimos = dados[-self.lags:].copy()
        
        for h in range(horizonte):
            pred = params.constante.copy()
            for i, coef in enumerate(params.coeficientes):
                idx = -(i + 1)
                if abs(idx) <= len(ultimos):
                    pred += coef @ ultimos[idx]
            
            previsoes[h] = pred
            ultimos = np.vstack([ultimos[1:], pred])
        
        std = np.sqrt(np.diag(self.resultado.sigma))
        z = stats.norm.ppf((1 + nivel_confianca) / 2)
        erros = z * std * np.sqrt(np.arange(1, horizonte + 1)).reshape(-1, 1)
        
        return PrevisaoVAR(
            valores=previsoes,
            intervalo_inferior=previsoes - erros,
            intervalo_superior=previsoes + erros,
            nivel_confianca=nivel_confianca
        )
    
    def causalidade_granger(self, variavel_efeito: int, variavel_causa: int) -> Dict:
        """Teste de causalidade de Granger."""
        if self._modelo is not None:
            try:
                test = self._modelo.test_causality(
                    self._nomes[variavel_efeito],
                    [self._nomes[variavel_causa]],
                    kind='f'
                )
                return {
                    'estatistica': test.test_statistic,
                    'p_valor': test.pvalue,
                    'graus_liberdade': test.df,
                    'causalidade': test.pvalue < 0.05
                }
            except:
                pass
        
        return {
            'estatistica': np.nan,
            'p_valor': np.nan,
            'graus_liberdade': (self.lags, len(self._dados) - 2 * self.lags),
            'causalidade': False
        }
    
    def matriz_causalidade(self) -> pd.DataFrame:
        """Matriz de causalidade de Granger entre todas as variáveis."""
        k = len(self._nomes)
        p_valores = np.zeros((k, k))
        
        for i in range(k):
            for j in range(k):
                if i != j:
                    result = self.causalidade_granger(i, j)
                    p_valores[i, j] = result['p_valor']
                else:
                    p_valores[i, j] = np.nan
        
        return pd.DataFrame(p_valores, index=self._nomes, columns=self._nomes)

if __name__ == "__main__":
    np.random.seed(42)
    n = 500
    k = 3
    
    # Simular VAR(2)
    dados = np.zeros((n, k))
    for t in range(2, n):
        dados[t] = 0.5 * dados[t-1] + 0.2 * dados[t-2] + np.random.randn(k) * 0.5
    
    # Seleção de ordem
    seletor = SeletorOrdemVAR(max_lags=8)
    melhor_lag, criterios = seletor.selecionar(dados)
    print(f"Melhor lag selecionado: {melhor_lag}")
    
    # Ajustar modelo
    modelo = ModeloVAR(lags=melhor_lag)
    resultado = modelo.ajustar(dados, ['x', 'y', 'z'])
    
    print(f"\nVAR({melhor_lag}) ajustado:")
    print(f"  AIC: {resultado.aic:.4f}")
    print(f"  BIC: {resultado.bic:.4f}")
    
    # Previsão
    previsao = modelo.prever(10)
    print(f"\nPrevisão (5 primeiros):")
    print(previsao.valores[:5])
    
    # Causalidade
    print("\nMatriz de causalidade (p-valores):")
    print(modelo.matriz_causalidade())
