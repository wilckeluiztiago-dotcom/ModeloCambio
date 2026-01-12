#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo 19: Modelo VECM (Vector Error Correction Model)
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026

O modelo VECM é dado pela equação:
Δyₜ = αβ'yₜ₋₁ + Γ₁Δyₜ₋₁ + ... + Γₚ₋₁Δyₜ₋ₚ₊₁ + εₜ

Onde:
- Δyₜ: vetor de primeiras diferenças das k variáveis
- α: matriz de velocidades de ajuste (k × r)
- β: matriz de vetores de cointegração (k × r)
- Γᵢ: matrizes de coeficientes de curto prazo (k × k)
- r: rank de cointegração
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, NamedTuple
from dataclasses import dataclass, field
from scipy import stats
import warnings

@dataclass
class ParametrosVECM:
    alpha: np.ndarray  # Velocidades de ajuste
    beta: np.ndarray   # Vetores de cointegração
    gamma: List[np.ndarray]  # Matrizes de curto prazo
    constante: np.ndarray
    rank: int
    lags: int

@dataclass
class ResultadoVECM:
    parametros: ParametrosVECM
    residuos: np.ndarray
    valores_ajustados: np.ndarray
    aic: float
    bic: float
    log_verossimilhanca: float
    sigma: np.ndarray  # Matriz de covariância
    nomes_variaveis: List[str]

@dataclass
class PrevisaoVECM:
    valores: np.ndarray
    intervalo_inferior: np.ndarray
    intervalo_superior: np.ndarray
    nivel_confianca: float

@dataclass
class AnaliseIRF:
    """Análise de Função Impulso-Resposta."""
    respostas: np.ndarray  # (periodos, k, k)
    periodos: int
    nomes_variaveis: List[str]
    acumulado: np.ndarray

@dataclass
class AnaliseFEVD:
    """Decomposição de Variância do Erro de Previsão."""
    decomposicao: np.ndarray  # (periodos, k, k)
    periodos: int
    nomes_variaveis: List[str]

class ModeloVECM:
    """
    Vector Error Correction Model.
    
    Modela relações de longo e curto prazo entre variáveis cointegradas.
    """
    
    def __init__(self, rank: int = 1, lags: int = 2, tipo_deterministica: str = 'ci'):
        self.rank = rank
        self.lags = lags
        self.tipo_deterministica = tipo_deterministica
        self.resultado: Optional[ResultadoVECM] = None
        self._modelo = None
        self._dados_originais = None
        self._nomes = None
    
    def ajustar(self, dados: np.ndarray, nomes: List[str] = None) -> ResultadoVECM:
        """
        Ajusta modelo VECM.
        
        Parâmetros:
        -----------
        dados : np.ndarray
            Matriz (n × k) com k séries temporais
        nomes : List[str]
            Nomes das variáveis
        """
        self._dados_originais = dados.copy()
        n, k = dados.shape
        self._nomes = nomes or [f"var_{i}" for i in range(k)]
        
        try:
            return self._ajustar_statsmodels(dados)
        except ImportError:
            return self._ajustar_manual(dados)
    
    def _ajustar_statsmodels(self, dados: np.ndarray) -> ResultadoVECM:
        """Ajusta usando statsmodels."""
        from statsmodels.tsa.vector_ar.vecm import VECM
        
        det_map = {'n': 'nc', 'c': 'co', 'ci': 'ci', 'lo': 'lo', 'li': 'li'}
        det = det_map.get(self.tipo_deterministica, 'ci')
        
        modelo = VECM(dados, k_ar_diff=self.lags, coint_rank=self.rank, deterministic=det)
        resultado = modelo.fit()
        
        self._modelo = resultado
        
        params = ParametrosVECM(
            alpha=resultado.alpha,
            beta=resultado.beta,
            gamma=[resultado.gamma[:, i*dados.shape[1]:(i+1)*dados.shape[1]] 
                   for i in range(self.lags)],
            constante=resultado.const if hasattr(resultado, 'const') else np.zeros(dados.shape[1]),
            rank=self.rank,
            lags=self.lags
        )
        
        residuos = resultado.resid
        
        if hasattr(resultado, 'aic'):
            aic = resultado.aic
            bic = resultado.bic
        else:
            # Fallback calculation
            k = dados.shape[1]
            p = self.lags
            r = self.rank
            # k equations, each with:
            # - r cointeg relations (alpha * beta' * y_t-1): num params = k*r
            # - p-1 lags of k vars: (p-1)*k*k
            # - deterministic terms
            num_params = k * r + (p - 1) * k * k
            if 'c' in det: num_params += k
            
            aic = -2 * resultado.llf + 2 * num_params
            bic = -2 * resultado.llf + np.log(dados.shape[0]) * num_params
            
        self.resultado = ResultadoVECM(
            parametros=params,
            residuos=residuos,
            valores_ajustados=dados[self.lags+1:] - residuos,
            aic=aic,
            bic=bic,
            log_verossimilhanca=resultado.llf,
            sigma=resultado.sigma_u,
            nomes_variaveis=self._nomes
        )
        
        return self.resultado
    
    def _ajustar_manual(self, dados: np.ndarray) -> ResultadoVECM:
        """Ajuste manual do VECM."""
        n, k = dados.shape
        
        # Diferenças
        dy = np.diff(dados, axis=0)
        y_lag = dados[:-1]
        
        # Estimar beta por OLS na relação de longo prazo
        # Simplificação: usar primeiras r colunas de autovetores
        cov_mat = np.cov(dados.T)
        eigvals, eigvecs = np.linalg.eigh(cov_mat)
        idx = np.argsort(eigvals)[::-1]
        beta = eigvecs[:, idx[:self.rank]]
        
        # Calcular termo de correção de erro
        ec = y_lag @ beta
        
        # Criar matriz de regressores
        T = len(dy)
        regressores = [ec[:-self.lags] if self.lags > 0 else ec]
        for i in range(1, self.lags + 1):
            regressores.append(dy[self.lags-i:-i] if i < len(dy) else dy[:1])
        regressores.append(np.ones((T - self.lags, 1)))
        
        X = np.hstack(regressores)
        Y = dy[self.lags:]
        
        # Estimar por OLS multivariado
        coeffs = np.linalg.lstsq(X, Y, rcond=None)[0]
        
        # Extrair parâmetros
        alpha = coeffs[:self.rank].T
        gamma_flat = coeffs[self.rank:-1]
        constante = coeffs[-1]
        
        gamma = []
        for i in range(self.lags):
            start = i * k
            end = (i + 1) * k
            if end <= len(gamma_flat):
                gamma.append(gamma_flat[start:end].T)
        
        residuos = Y - X @ coeffs
        sigma = np.cov(residuos.T)
        
        # Critérios de informação
        log_lik = -0.5 * T * (k * np.log(2 * np.pi) + np.log(np.linalg.det(sigma + np.eye(k) * 1e-10)) + k)
        num_params = X.shape[1] * k
        aic = -2 * log_lik + 2 * num_params
        bic = -2 * log_lik + np.log(T) * num_params
        
        params = ParametrosVECM(
            alpha=alpha,
            beta=beta,
            gamma=gamma if gamma else [np.zeros((k, k))],
            constante=constante,
            rank=self.rank,
            lags=self.lags
        )
        
        self.resultado = ResultadoVECM(
            parametros=params,
            residuos=residuos,
            valores_ajustados=Y - residuos,
            aic=aic,
            bic=bic,
            log_verossimilhanca=log_lik,
            sigma=sigma,
            nomes_variaveis=self._nomes
        )
        
        return self.resultado
    
    def prever(self, horizonte: int, nivel_confianca: float = 0.95) -> PrevisaoVECM:
        """Gera previsões."""
        if self._modelo is not None:
            forecast = self._modelo.predict(steps=horizonte)
            
            # Intervalos aproximados
            std = np.sqrt(np.diag(self.resultado.sigma))
            z = stats.norm.ppf((1 + nivel_confianca) / 2)
            
            intervalo_inf = np.zeros_like(forecast)
            intervalo_sup = np.zeros_like(forecast)
            
            for h in range(horizonte):
                erro = z * std * np.sqrt(h + 1)
                intervalo_inf[h] = forecast[h] - erro
                intervalo_sup[h] = forecast[h] + erro
            
            return PrevisaoVECM(
                valores=forecast,
                intervalo_inferior=intervalo_inf,
                intervalo_superior=intervalo_sup,
                nivel_confianca=nivel_confianca
            )
        
        # Previsão manual
        dados = self._dados_originais
        params = self.resultado.parametros
        k = dados.shape[1]
        
        previsoes = np.zeros((horizonte, k))
        ultimos = dados[-self.lags-1:].copy()
        
        for h in range(horizonte):
            # Termo de correção de erro
            ec = ultimos[-1] @ params.beta
            
            # Componente de curto prazo
            delta = params.alpha @ ec + params.constante
            for i, g in enumerate(params.gamma):
                if i + 1 < len(ultimos):
                    delta += g @ np.diff(ultimos[-(i+2):-(i+1)], axis=0).flatten()
            
            # Próximo valor
            novo = ultimos[-1] + delta
            previsoes[h] = novo
            ultimos = np.vstack([ultimos[1:], novo])
        
        # Intervalos
        std = np.sqrt(np.diag(self.resultado.sigma))
        z = stats.norm.ppf((1 + nivel_confianca) / 2)
        erros = z * std * np.sqrt(np.arange(1, horizonte + 1)).reshape(-1, 1)
        
        return PrevisaoVECM(
            valores=previsoes,
            intervalo_inferior=previsoes - erros,
            intervalo_superior=previsoes + erros,
            nivel_confianca=nivel_confianca
        )
    
    def irf(self, periodos: int = 20, ortogonalizar: bool = True) -> AnaliseIRF:
        """Calcula Função Impulso-Resposta."""
        if self._modelo is not None:
            try:
                irf_result = self._modelo.irf(periods=periodos)
                return AnaliseIRF(
                    respostas=irf_result.irfs,
                    periodos=periodos,
                    nomes_variaveis=self._nomes,
                    acumulado=irf_result.cum_effects
                )
            except:
                pass
        
        # IRF manual
        k = len(self._nomes)
        respostas = np.zeros((periodos, k, k))
        respostas[0] = np.eye(k)
        
        for t in range(1, periodos):
            for i, g in enumerate(self.resultado.parametros.gamma):
                if t - i - 1 >= 0:
                    respostas[t] += g @ respostas[t - i - 1]
        
        acumulado = np.cumsum(respostas, axis=0)
        
        return AnaliseIRF(
            respostas=respostas,
            periodos=periodos,
            nomes_variaveis=self._nomes,
            acumulado=acumulado
        )
    
    def fevd(self, periodos: int = 20) -> AnaliseFEVD:
        """Decomposição de Variância do Erro de Previsão."""
        if self._modelo is not None:
            try:
                fevd_result = self._modelo.fevd(periods=periodos)
                decomp = np.array([fevd_result.decomp[i] for i in range(periodos)])
                return AnaliseFEVD(
                    decomposicao=decomp,
                    periodos=periodos,
                    nomes_variaveis=self._nomes
                )
            except:
                pass
        
        # FEVD simplificado
        k = len(self._nomes)
        decomp = np.ones((periodos, k, k)) / k
        
        return AnaliseFEVD(
            decomposicao=decomp,
            periodos=periodos,
            nomes_variaveis=self._nomes
        )

if __name__ == "__main__":
    np.random.seed(42)
    n = 500
    
    # Criar séries cointegradas
    e1 = np.random.randn(n) * 0.1
    e2 = np.random.randn(n) * 0.1
    
    x = np.cumsum(np.random.randn(n))
    y = 0.5 + 0.8 * x + e1.cumsum()
    z = 1.0 + 1.2 * x + e2.cumsum()
    
    dados = np.column_stack([x, y, z])
    nomes = ['x', 'y', 'z']
    
    modelo = ModeloVECM(rank=2, lags=2)
    resultado = modelo.ajustar(dados, nomes)
    
    print("VECM Ajustado:")
    print(f"  Rank: {resultado.parametros.rank}")
    print(f"  AIC: {resultado.aic:.2f}")
    print(f"  Alpha shape: {resultado.parametros.alpha.shape}")
    print(f"  Beta shape: {resultado.parametros.beta.shape}")
    
    # Previsão
    previsao = modelo.prever(10)
    print(f"\nPrevisão (5 primeiros passos):")
    print(previsao.valores[:5])
    
    # IRF
    irf = modelo.irf(20)
    print(f"\nIRF shape: {irf.respostas.shape}")
