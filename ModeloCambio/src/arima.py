#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo 17: Modelo ARIMA
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, NamedTuple
from dataclasses import dataclass, field
from scipy import stats
from scipy.optimize import minimize
import warnings

class OrdemARIMA(NamedTuple):
    p: int
    d: int
    q: int

class OrdemSARIMA(NamedTuple):
    p: int
    d: int
    q: int
    P: int
    D: int
    Q: int
    s: int

@dataclass
class ParametrosARIMA:
    ar: np.ndarray
    ma: np.ndarray
    constante: float
    variancia: float
    ordem: OrdemARIMA

@dataclass
class ResultadoARIMA:
    parametros: ParametrosARIMA
    residuos: np.ndarray
    valores_ajustados: np.ndarray
    aic: float
    bic: float
    hqic: float
    log_verossimilhanca: float
    convergiu: bool

@dataclass
class PrevisaoARIMA:
    valores: np.ndarray
    intervalo_inferior: np.ndarray
    intervalo_superior: np.ndarray
    nivel_confianca: float

class SeletorOrdem:
    """Seletor automático de ordem ARIMA."""
    
    def __init__(self, max_p: int = 5, max_d: int = 2, max_q: int = 5,
                 criterio: str = 'aic'):
        self.max_p = max_p
        self.max_d = max_d
        self.max_q = max_q
        self.criterio = criterio
    
    def selecionar(self, serie: np.ndarray) -> Tuple[OrdemARIMA, float]:
        """Seleciona melhor ordem por grid search."""
        melhor_ordem = OrdemARIMA(1, 1, 1)
        melhor_criterio = np.inf
        
        for d in range(self.max_d + 1):
            for p in range(self.max_p + 1):
                for q in range(self.max_q + 1):
                    if p == 0 and q == 0:
                        continue
                    try:
                        modelo = ModeloARIMA(OrdemARIMA(p, d, q))
                        resultado = modelo.ajustar(serie)
                        
                        if self.criterio == 'aic':
                            valor = resultado.aic
                        elif self.criterio == 'bic':
                            valor = resultado.bic
                        else:
                            valor = resultado.hqic
                        
                        if valor < melhor_criterio:
                            melhor_criterio = valor
                            melhor_ordem = OrdemARIMA(p, d, q)
                    except:
                        continue
        
        return melhor_ordem, melhor_criterio

class ModeloARIMA:
    """Modelo ARIMA(p,d,q)."""
    
    def __init__(self, ordem: OrdemARIMA = None):
        self.ordem = ordem or OrdemARIMA(1, 1, 1)
        self.resultado: Optional[ResultadoARIMA] = None
        self._serie_original: np.ndarray = None
        self._serie_diff: np.ndarray = None
    
    def _diferenciar(self, serie: np.ndarray, d: int) -> np.ndarray:
        """Aplica diferenciação."""
        resultado = serie.copy()
        for _ in range(d):
            resultado = np.diff(resultado)
        return resultado
    
    def _integrar(self, serie_diff: np.ndarray, valores_iniciais: np.ndarray) -> np.ndarray:
        """Reverte diferenciação."""
        resultado = serie_diff.copy()
        for val in reversed(valores_iniciais):
            resultado = np.concatenate([[val], np.cumsum(resultado) + val])
        return resultado
    
    def ajustar(self, serie: np.ndarray) -> ResultadoARIMA:
        """Ajusta modelo ARIMA aos dados."""
        self._serie_original = serie.copy()
        
        # Diferenciação
        if self.ordem.d > 0:
            self._serie_diff = self._diferenciar(serie, self.ordem.d)
            self._valores_iniciais = serie[:self.ordem.d]
        else:
            self._serie_diff = serie.copy()
            self._valores_iniciais = np.array([])
        
        # Tentar statsmodels primeiro
        try:
            return self._ajustar_statsmodels(serie)
        except ImportError:
            return self._ajustar_manual()
    
    def _ajustar_statsmodels(self, serie: np.ndarray) -> ResultadoARIMA:
        """Ajusta usando statsmodels."""
        from statsmodels.tsa.arima.model import ARIMA
        
        modelo = ARIMA(serie, order=(self.ordem.p, self.ordem.d, self.ordem.q))
        resultado = modelo.fit()
        
        ar = resultado.arparams if self.ordem.p > 0 else np.array([])
        ma = resultado.maparams if self.ordem.q > 0 else np.array([])
        
        params = ParametrosARIMA(
            ar=ar,
            ma=ma,
            constante=resultado.params[0] if 'const' in resultado.param_names else 0.0,
            variancia=resultado.scale,
            ordem=self.ordem
        )
        
        self.resultado = ResultadoARIMA(
            parametros=params,
            residuos=resultado.resid,
            valores_ajustados=resultado.fittedvalues,
            aic=resultado.aic,
            bic=resultado.bic,
            hqic=resultado.hqic,
            log_verossimilhanca=resultado.llf,
            convergiu=True
        )
        
        self._modelo_sm = resultado
        return self.resultado
    
    def _ajustar_manual(self) -> ResultadoARIMA:
        """Ajuste manual por máxima verossimilhança."""
        y = self._serie_diff
        n = len(y)
        p, q = self.ordem.p, self.ordem.q
        
        # Inicialização
        num_params = p + q + 2  # AR + MA + const + var
        x0 = np.zeros(num_params)
        x0[-1] = np.var(y)
        
        def neg_log_likelihood(params):
            ar = params[:p] if p > 0 else np.array([])
            ma = params[p:p+q] if q > 0 else np.array([])
            const = params[p+q]
            var = max(params[p+q+1], 1e-10)
            
            residuos = self._calcular_residuos(y, ar, ma, const)
            nll = 0.5 * n * np.log(2 * np.pi * var) + 0.5 * np.sum(residuos**2) / var
            return nll
        
        result = minimize(neg_log_likelihood, x0, method='L-BFGS-B')
        
        ar = result.x[:p] if p > 0 else np.array([])
        ma = result.x[p:p+q] if q > 0 else np.array([])
        const = result.x[p+q]
        var = max(result.x[p+q+1], 1e-10)
        
        residuos = self._calcular_residuos(y, ar, ma, const)
        valores_ajustados = y - residuos
        
        # Critérios de informação
        k = num_params
        log_lik = -result.fun
        aic = 2 * k - 2 * log_lik
        bic = k * np.log(n) - 2 * log_lik
        hqic = 2 * k * np.log(np.log(n)) - 2 * log_lik
        
        params = ParametrosARIMA(ar=ar, ma=ma, constante=const, variancia=var, ordem=self.ordem)
        
        self.resultado = ResultadoARIMA(
            parametros=params,
            residuos=residuos,
            valores_ajustados=valores_ajustados,
            aic=aic, bic=bic, hqic=hqic,
            log_verossimilhanca=log_lik,
            convergiu=result.success
        )
        
        return self.resultado
    
    def _calcular_residuos(self, y: np.ndarray, ar: np.ndarray, 
                           ma: np.ndarray, const: float) -> np.ndarray:
        """Calcula resíduos do modelo ARMA."""
        n = len(y)
        p, q = len(ar), len(ma)
        residuos = np.zeros(n)
        
        for t in range(n):
            pred = const
            for i in range(min(p, t)):
                pred += ar[i] * y[t - i - 1]
            for j in range(min(q, t)):
                pred += ma[j] * residuos[t - j - 1]
            residuos[t] = y[t] - pred
        
        return residuos
    
    def prever(self, horizonte: int, nivel_confianca: float = 0.95) -> PrevisaoARIMA:
        """Gera previsões."""
        if self.resultado is None:
            raise ValueError("Modelo não ajustado")
        
        # Usar statsmodels se disponível
        if hasattr(self, '_modelo_sm'):
            forecast = self._modelo_sm.get_forecast(steps=horizonte)
            conf_int = forecast.conf_int(alpha=1 - nivel_confianca)
            
            return PrevisaoARIMA(
                valores=forecast.predicted_mean.values,
                intervalo_inferior=conf_int.iloc[:, 0].values,
                intervalo_superior=conf_int.iloc[:, 1].values,
                nivel_confianca=nivel_confianca
            )
        
        # Previsão manual
        params = self.resultado.parametros
        y = self._serie_diff
        residuos = self.resultado.residuos
        
        previsoes = np.zeros(horizonte)
        for h in range(horizonte):
            pred = params.constante
            for i, ar in enumerate(params.ar):
                if h - i - 1 >= 0:
                    pred += ar * previsoes[h - i - 1]
                else:
                    pred += ar * y[len(y) + h - i - 1]
            previsoes[h] = pred
        
        # Integrar se necessário
        if self.ordem.d > 0:
            ultimo_valor = self._serie_original[-1]
            for _ in range(self.ordem.d):
                previsoes = np.cumsum(np.concatenate([[ultimo_valor], previsoes]))[1:]
        
        # Intervalos de confiança
        z = stats.norm.ppf((1 + nivel_confianca) / 2)
        std = np.sqrt(params.variancia)
        erro = z * std * np.sqrt(np.arange(1, horizonte + 1))
        
        return PrevisaoARIMA(
            valores=previsoes,
            intervalo_inferior=previsoes - erro,
            intervalo_superior=previsoes + erro,
            nivel_confianca=nivel_confianca
        )
    
    def diagnostico(self) -> Dict:
        """Diagnóstico dos resíduos."""
        if self.resultado is None:
            raise ValueError("Modelo não ajustado")
        
        residuos = self.resultado.residuos
        
        # Estatística Ljung-Box
        n = len(residuos)
        lags = min(20, n // 5)
        acf = np.correlate(residuos, residuos, mode='full')[n-1:n-1+lags+1]
        acf = acf / acf[0]
        
        q_stat = n * (n + 2) * np.sum(acf[1:]**2 / (n - np.arange(1, lags + 1)))
        p_ljung = 1 - stats.chi2.cdf(q_stat, lags)
        
        # Teste Jarque-Bera
        jb_stat, jb_p = stats.jarque_bera(residuos)
        
        return {
            'ljung_box_stat': q_stat,
            'ljung_box_pval': p_ljung,
            'jarque_bera_stat': jb_stat,
            'jarque_bera_pval': jb_p,
            'media_residuos': np.mean(residuos),
            'std_residuos': np.std(residuos),
            'residuos_normais': jb_p > 0.05,
            'residuos_independentes': p_ljung > 0.05
        }

if __name__ == "__main__":
    np.random.seed(42)
    
    # Simular série AR(2)
    n = 500
    serie = np.zeros(n)
    for t in range(2, n):
        serie[t] = 0.5 * serie[t-1] - 0.3 * serie[t-2] + np.random.randn()
    
    # Ajustar modelo
    modelo = ModeloARIMA(OrdemARIMA(2, 0, 0))
    resultado = modelo.ajustar(serie)
    
    print(f"Ordem: {resultado.parametros.ordem}")
    print(f"AR: {resultado.parametros.ar}")
    print(f"AIC: {resultado.aic:.2f}")
    
    # Previsão
    previsao = modelo.prever(30)
    print(f"Previsão (5 primeiros): {previsao.valores[:5]}")
    
    # Diagnóstico
    diag = modelo.diagnostico()
    print(f"Resíduos normais: {diag['residuos_normais']}")
    print(f"Resíduos independentes: {diag['residuos_independentes']}")
