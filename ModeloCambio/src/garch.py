#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo 21: Modelos GARCH
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026

Modelos de volatilidade condicional:

GARCH(p,q): σ²ₜ = ω + Σαᵢε²ₜ₋ᵢ + Σβⱼσ²ₜ₋ⱼ
EGARCH: log(σ²ₜ) = ω + Σαᵢ[|zₜ₋ᵢ| - E|zₜ₋ᵢ|] + Σγᵢzₜ₋ᵢ + Σβⱼlog(σ²ₜ₋ⱼ)
GJR-GARCH: σ²ₜ = ω + Σ(αᵢ + γᵢIₜ₋ᵢ)ε²ₜ₋ᵢ + Σβⱼσ²ₜ₋ⱼ
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
from scipy import stats
from scipy.optimize import minimize
from enum import Enum, auto

class TipoGARCH(Enum):
    GARCH = auto()
    EGARCH = auto()
    GJR_GARCH = auto()
    APARCH = auto()

class DistribuicaoErros(Enum):
    NORMAL = auto()
    STUDENT_T = auto()
    SKEWED_T = auto()
    GED = auto()

@dataclass
class ParametrosGARCH:
    omega: float
    alpha: np.ndarray
    beta: np.ndarray
    gamma: Optional[np.ndarray]  # Assimetria (GJR, EGARCH)
    nu: Optional[float]  # Graus de liberdade (t-Student)
    tipo: TipoGARCH
    distribuicao: DistribuicaoErros

@dataclass
class ResultadoGARCH:
    parametros: ParametrosGARCH
    volatilidade_condicional: np.ndarray
    residuos_padronizados: np.ndarray
    log_verossimilhanca: float
    aic: float
    bic: float
    persistencia: float
    variancia_incondicional: float

@dataclass
class PrevisaoVolatilidade:
    volatilidade: np.ndarray
    intervalo_inferior: np.ndarray
    intervalo_superior: np.ndarray

class ModeloGARCH:
    """Modelo GARCH e variantes."""
    
    def __init__(self, p: int = 1, q: int = 1, tipo: TipoGARCH = TipoGARCH.GARCH,
                 distribuicao: DistribuicaoErros = DistribuicaoErros.STUDENT_T):
        self.p = p
        self.q = q
        self.tipo = tipo
        self.distribuicao = distribuicao
        self.resultado: Optional[ResultadoGARCH] = None
        self._modelo = None
        self._retornos = None
    
    def ajustar(self, retornos: np.ndarray) -> ResultadoGARCH:
        """Ajusta modelo GARCH aos retornos."""
        self._retornos = retornos.copy()
        
        try:
            return self._ajustar_arch(retornos)
        except ImportError:
            return self._ajustar_manual(retornos)
    
    def _ajustar_arch(self, retornos: np.ndarray) -> ResultadoGARCH:
        """Ajusta usando biblioteca arch."""
        from arch import arch_model
        
        vol_map = {
            TipoGARCH.GARCH: 'Garch',
            TipoGARCH.EGARCH: 'EGarch',
            TipoGARCH.GJR_GARCH: 'Garch',
            TipoGARCH.APARCH: 'APARCH'
        }
        
        dist_map = {
            DistribuicaoErros.NORMAL: 'Normal',
            DistribuicaoErros.STUDENT_T: 't',
            DistribuicaoErros.SKEWED_T: 'skewt',
            DistribuicaoErros.GED: 'ged'
        }
        
        o = 1 if self.tipo == TipoGARCH.GJR_GARCH else 0
        
        modelo = arch_model(
            retornos * 100,  # Escala para melhor convergência
            vol=vol_map[self.tipo],
            p=self.p, q=self.q, o=o,
            dist=dist_map[self.distribuicao]
        )
        
        resultado = modelo.fit(disp='off')
        self._modelo = resultado
        
        # Extrair parâmetros
        omega = resultado.params['omega']
        
        alpha = np.array([resultado.params.get(f'alpha[{i+1}]', 0.0) for i in range(self.q)])
        beta = np.array([resultado.params.get(f'beta[{i+1}]', 0.0) for i in range(self.p)])
        
        gamma = None
        if self.tipo in [TipoGARCH.GJR_GARCH, TipoGARCH.EGARCH]:
            gamma = np.array([resultado.params.get(f'gamma[{i+1}]', 0.0) for i in range(self.q)])
        
        nu = resultado.params.get('nu', None)
        
        params = ParametrosGARCH(
            omega=omega / 10000,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            nu=nu,
            tipo=self.tipo,
            distribuicao=self.distribuicao
        )
        
        vol_cond = resultado.conditional_volatility / 100
        residuos_pad = resultado.resid / resultado.conditional_volatility
        
        persistencia = np.sum(alpha) + np.sum(beta)
        if gamma is not None and self.tipo == TipoGARCH.GJR_GARCH:
            persistencia += 0.5 * np.sum(gamma)
        
        var_incond = params.omega / (1 - persistencia) if persistencia < 1 else np.var(retornos)
        
        self.resultado = ResultadoGARCH(
            parametros=params,
            volatilidade_condicional=vol_cond,
            residuos_padronizados=residuos_pad,
            log_verossimilhanca=resultado.loglikelihood,
            aic=resultado.aic,
            bic=resultado.bic,
            persistencia=persistencia,
            variancia_incondicional=var_incond
        )
        
        return self.resultado
    
    def _ajustar_manual(self, retornos: np.ndarray) -> ResultadoGARCH:
        """Ajuste manual por MLE."""
        n = len(retornos)
        var_incond = np.var(retornos)
        
        # Parâmetros: omega, alpha(q), beta(p)
        num_params = 1 + self.q + self.p
        x0 = np.zeros(num_params)
        x0[0] = var_incond * 0.05
        x0[1:1+self.q] = 0.1 / self.q
        x0[1+self.q:] = 0.8 / self.p
        
        bounds = [(1e-10, None)] + [(0, 1)] * (self.q + self.p)
        
        def neg_log_lik(params):
            omega = params[0]
            alpha = params[1:1+self.q]
            beta = params[1+self.q:]
            
            sigma2 = np.zeros(n)
            sigma2[0] = var_incond
            
            for t in range(1, n):
                sigma2[t] = omega
                for i in range(min(self.q, t)):
                    sigma2[t] += alpha[i] * retornos[t-i-1]**2
                for j in range(min(self.p, t)):
                    sigma2[t] += beta[j] * sigma2[t-j-1]
                sigma2[t] = max(sigma2[t], 1e-10)
            
            # Log-verossimilhança normal
            ll = -0.5 * np.sum(np.log(2 * np.pi) + np.log(sigma2) + retornos**2 / sigma2)
            return -ll
        
        result = minimize(neg_log_lik, x0, method='L-BFGS-B', bounds=bounds)
        
        omega = result.x[0]
        alpha = result.x[1:1+self.q]
        beta = result.x[1+self.q:]
        
        # Recalcular volatilidade
        sigma2 = np.zeros(n)
        sigma2[0] = var_incond
        for t in range(1, n):
            sigma2[t] = omega
            for i in range(min(self.q, t)):
                sigma2[t] += alpha[i] * retornos[t-i-1]**2
            for j in range(min(self.p, t)):
                sigma2[t] += beta[j] * sigma2[t-j-1]
        
        vol_cond = np.sqrt(sigma2)
        residuos_pad = retornos / vol_cond
        
        persistencia = np.sum(alpha) + np.sum(beta)
        var_incond_est = omega / (1 - persistencia) if persistencia < 1 else var_incond
        
        log_lik = -result.fun
        k = num_params
        aic = 2 * k - 2 * log_lik
        bic = k * np.log(n) - 2 * log_lik
        
        params = ParametrosGARCH(
            omega=omega, alpha=alpha, beta=beta,
            gamma=None, nu=None,
            tipo=self.tipo, distribuicao=self.distribuicao
        )
        
        self.resultado = ResultadoGARCH(
            parametros=params,
            volatilidade_condicional=vol_cond,
            residuos_padronizados=residuos_pad,
            log_verossimilhanca=log_lik,
            aic=aic, bic=bic,
            persistencia=persistencia,
            variancia_incondicional=var_incond_est
        )
        
        return self.resultado
    
    def prever(self, horizonte: int) -> PrevisaoVolatilidade:
        """Prevê volatilidade futura."""
        if self._modelo is not None:
            forecast = self._modelo.forecast(horizon=horizonte)
            vol_prev = np.sqrt(forecast.variance.values[-1]) / 100
            
            return PrevisaoVolatilidade(
                volatilidade=vol_prev,
                intervalo_inferior=vol_prev * 0.7,
                intervalo_superior=vol_prev * 1.3
            )
        
        # Previsão manual
        params = self.resultado.parametros
        retornos = self._retornos
        vol = self.resultado.volatilidade_condicional
        
        sigma2_prev = np.zeros(horizonte)
        sigma2_atual = vol[-1]**2
        e2_atual = retornos[-1]**2
        
        for h in range(horizonte):
            if h == 0:
                sigma2_prev[h] = params.omega + np.sum(params.alpha) * e2_atual + np.sum(params.beta) * sigma2_atual
            else:
                sigma2_prev[h] = params.omega + (np.sum(params.alpha) + np.sum(params.beta)) * sigma2_prev[h-1]
        
        vol_prev = np.sqrt(sigma2_prev)
        
        return PrevisaoVolatilidade(
            volatilidade=vol_prev,
            intervalo_inferior=vol_prev * 0.7,
            intervalo_superior=vol_prev * 1.3
        )
    
    def simular(self, n_passos: int, n_simulacoes: int = 1000) -> np.ndarray:
        """Simula trajetórias de volatilidade."""
        params = self.resultado.parametros
        var_incond = self.resultado.variancia_incondicional
        
        simulacoes = np.zeros((n_simulacoes, n_passos))
        
        for sim in range(n_simulacoes):
            sigma2 = np.zeros(n_passos)
            epsilon = np.zeros(n_passos)
            sigma2[0] = var_incond
            
            for t in range(n_passos):
                if self.distribuicao == DistribuicaoErros.STUDENT_T and params.nu:
                    z = stats.t.rvs(params.nu)
                else:
                    z = np.random.randn()
                
                epsilon[t] = z * np.sqrt(sigma2[t])
                
                if t < n_passos - 1:
                    sigma2[t+1] = params.omega
                    for i in range(min(self.q, t+1)):
                        sigma2[t+1] += params.alpha[i] * epsilon[t-i]**2
                    for j in range(min(self.p, t+1)):
                        sigma2[t+1] += params.beta[j] * sigma2[t-j]
            
            simulacoes[sim] = np.sqrt(sigma2)
        
        return simulacoes
    
    def news_impact_curve(self, range_shock: Tuple[float, float] = (-3, 3),
                          n_pontos: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """Calcula curva de impacto de notícias."""
        params = self.resultado.parametros
        var_incond = self.resultado.variancia_incondicional
        
        shocks = np.linspace(range_shock[0], range_shock[1], n_pontos)
        sigma_incond = np.sqrt(var_incond)
        
        impacto = np.zeros(n_pontos)
        
        for i, z in enumerate(shocks):
            epsilon = z * sigma_incond
            
            if self.tipo == TipoGARCH.GARCH:
                impacto[i] = params.omega + params.alpha[0] * epsilon**2 + params.beta[0] * var_incond
            elif self.tipo == TipoGARCH.GJR_GARCH and params.gamma is not None:
                indicator = 1 if epsilon < 0 else 0
                impacto[i] = params.omega + (params.alpha[0] + params.gamma[0] * indicator) * epsilon**2 + params.beta[0] * var_incond
        
        return shocks * sigma_incond, np.sqrt(impacto)

if __name__ == "__main__":
    np.random.seed(42)
    
    # Simular retornos com volatilidade GARCH
    n = 1000
    sigma2 = np.zeros(n)
    retornos = np.zeros(n)
    omega, alpha, beta = 0.0001, 0.1, 0.85
    sigma2[0] = omega / (1 - alpha - beta)
    
    for t in range(1, n):
        retornos[t] = np.random.randn() * np.sqrt(sigma2[t-1])
        sigma2[t] = omega + alpha * retornos[t-1]**2 + beta * sigma2[t-1]
    
    # Ajustar modelo
    modelo = ModeloGARCH(p=1, q=1, tipo=TipoGARCH.GARCH)
    resultado = modelo.ajustar(retornos)
    
    print("GARCH(1,1) ajustado:")
    print(f"  omega: {resultado.parametros.omega:.6f}")
    print(f"  alpha: {resultado.parametros.alpha}")
    print(f"  beta: {resultado.parametros.beta}")
    print(f"  Persistência: {resultado.persistencia:.4f}")
    print(f"  AIC: {resultado.aic:.2f}")
    
    # Previsão
    previsao = modelo.prever(10)
    print(f"\nVolatilidade prevista:")
    print(previsao.volatilidade)
