#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo 18: Modelo ARIMAX
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
from scipy import stats
from arima import OrdemARIMA, OrdemSARIMA

@dataclass
class ParametrosARIMAX:
    ar: np.ndarray
    ma: np.ndarray
    exog_coefs: np.ndarray
    constante: float
    variancia: float
    ordem: OrdemARIMA
    nomes_exog: List[str]

@dataclass
class ResultadoARIMAX:
    parametros: ParametrosARIMAX
    residuos: np.ndarray
    valores_ajustados: np.ndarray
    aic: float
    bic: float
    log_verossimilhanca: float
    r_quadrado: float
    convergiu: bool

@dataclass
class PrevisaoARIMAX:
    valores: np.ndarray
    intervalo_inferior: np.ndarray
    intervalo_superior: np.ndarray
    nivel_confianca: float

class ModeloARIMAX:
    """
    Modelo ARIMAX - ARIMA com Variáveis Exógenas.
    
    Equação:
    (1 - φ₁B - ... - φₚBᵖ)(1 - B)ᵈ yₜ = c + β₁x₁ₜ + ... + βₖxₖₜ + (1 + θ₁B + ... + θqBq)εₜ
    
    Onde:
    - yₜ: variável dependente (taxa de câmbio)
    - xᵢₜ: variáveis exógenas (SELIC, VIX, etc.)
    - φᵢ: coeficientes AR
    - θⱼ: coeficientes MA
    - βₖ: coeficientes das variáveis exógenas
    - B: operador de defasagem
    """
    
    def __init__(self, ordem: OrdemARIMA = None, nomes_exog: List[str] = None):
        self.ordem = ordem or OrdemARIMA(1, 1, 1)
        self.nomes_exog = nomes_exog or []
        self.resultado: Optional[ResultadoARIMAX] = None
        self._modelo = None
        self._serie_original = None
        self._exog_original = None
    
    def ajustar(self, y: np.ndarray, exog: np.ndarray,
                nomes_exog: List[str] = None) -> ResultadoARIMAX:
        """
        Ajusta modelo ARIMAX.
        
        Parâmetros:
        -----------
        y : np.ndarray
            Série temporal dependente (variável alvo)
        exog : np.ndarray
            Matriz de variáveis exógenas (n x k)
        nomes_exog : List[str]
            Nomes das variáveis exógenas
        """
        self._serie_original = y.copy()
        self._exog_original = exog.copy()
        
        if nomes_exog:
            self.nomes_exog = nomes_exog
        elif not self.nomes_exog:
            self.nomes_exog = [f"exog_{i}" for i in range(exog.shape[1])]
        
        try:
            return self._ajustar_statsmodels(y, exog)
        except ImportError:
            return self._ajustar_manual(y, exog)
    
    def _ajustar_statsmodels(self, y: np.ndarray, exog: np.ndarray) -> ResultadoARIMAX:
        """Ajusta usando statsmodels."""
        from statsmodels.tsa.arima.model import ARIMA
        
        modelo = ARIMA(y, exog=exog, order=(self.ordem.p, self.ordem.d, self.ordem.q))
        resultado = modelo.fit()
        
        # Extrair coeficientes
        ar = resultado.arparams if self.ordem.p > 0 else np.array([])
        ma = resultado.maparams if self.ordem.q > 0 else np.array([])
        
        # Mapear nomes para valores
        params_dict = dict(zip(resultado.param_names, resultado.params))
        
        # Coeficientes exógenos
        n_exog = exog.shape[1]
        param_names = resultado.param_names
        exog_coefs = []
        for name in param_names:
            if name.startswith('x') or name in self.nomes_exog:
                exog_coefs.append(params_dict[name])
        exog_coefs = np.array(exog_coefs[:n_exog])
        
        constante = params_dict.get('const', 0.0)
        
        params = ParametrosARIMAX(
            ar=ar,
            ma=ma,
            exog_coefs=exog_coefs,
            constante=constante,
            variancia=resultado.scale,
            ordem=self.ordem,
            nomes_exog=self.nomes_exog
        )
        
        # Calcular R²
        ss_res = np.sum(resultado.resid**2)
        ss_tot = np.sum((y - np.mean(y))**2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        
        self.resultado = ResultadoARIMAX(
            parametros=params,
            residuos=resultado.resid,
            valores_ajustados=resultado.fittedvalues,
            aic=resultado.aic,
            bic=resultado.bic,
            log_verossimilhanca=resultado.llf,
            r_quadrado=r_squared,
            convergiu=True
        )
        
        self._modelo = resultado
        return self.resultado
    
    def _ajustar_manual(self, y: np.ndarray, exog: np.ndarray) -> ResultadoARIMAX:
        """Ajuste manual."""
        from scipy.optimize import minimize
        
        n = len(y)
        p, d, q = self.ordem
        k = exog.shape[1]
        
        # Diferenciar
        if d > 0:
            y_diff = np.diff(y, n=d)
            exog_diff = np.diff(exog, n=d, axis=0)
        else:
            y_diff = y
            exog_diff = exog
        
        n_diff = len(y_diff)
        
        # Número de parâmetros: p AR + q MA + k exog + const + var
        num_params = p + q + k + 2
        x0 = np.zeros(num_params)
        x0[-1] = np.var(y_diff)
        
        def neg_log_lik(params):
            ar = params[:p] if p > 0 else np.array([])
            ma = params[p:p+q] if q > 0 else np.array([])
            beta = params[p+q:p+q+k]
            const = params[p+q+k]
            var = max(params[p+q+k+1], 1e-10)
            
            # Resíduos
            residuos = np.zeros(n_diff)
            for t in range(n_diff):
                pred = const + np.dot(exog_diff[t], beta)
                for i in range(min(p, t)):
                    pred += ar[i] * y_diff[t-i-1]
                for j in range(min(q, t)):
                    pred += ma[j] * residuos[t-j-1]
                residuos[t] = y_diff[t] - pred
            
            nll = 0.5 * n_diff * np.log(2 * np.pi * var) + 0.5 * np.sum(residuos**2) / var
            return nll
        
        result = minimize(neg_log_lik, x0, method='L-BFGS-B')
        
        ar = result.x[:p] if p > 0 else np.array([])
        ma = result.x[p:p+q] if q > 0 else np.array([])
        beta = result.x[p+q:p+q+k]
        const = result.x[p+q+k]
        var = max(result.x[p+q+k+1], 1e-10)
        
        # Recalcular resíduos
        residuos = np.zeros(n_diff)
        for t in range(n_diff):
            pred = const + np.dot(exog_diff[t], beta)
            for i in range(min(p, t)):
                pred += ar[i] * y_diff[t-i-1]
            for j in range(min(q, t)):
                pred += ma[j] * residuos[t-j-1]
            residuos[t] = y_diff[t] - pred
        
        # Critérios
        log_lik = -result.fun
        aic = 2 * num_params - 2 * log_lik
        bic = num_params * np.log(n_diff) - 2 * log_lik
        
        params = ParametrosARIMAX(
            ar=ar, ma=ma, exog_coefs=beta,
            constante=const, variancia=var,
            ordem=self.ordem, nomes_exog=self.nomes_exog
        )
        
        ss_res = np.sum(residuos**2)
        ss_tot = np.sum((y_diff - np.mean(y_diff))**2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        
        self.resultado = ResultadoARIMAX(
            parametros=params,
            residuos=residuos,
            valores_ajustados=y_diff - residuos,
            aic=aic, bic=bic,
            log_verossimilhanca=log_lik,
            r_quadrado=r_squared,
            convergiu=result.success
        )
        
        return self.resultado
    
    def prever(self, horizonte: int, exog_futuro: np.ndarray,
               nivel_confianca: float = 0.95) -> PrevisaoARIMAX:
        """
        Gera previsões com variáveis exógenas futuras.
        
        Parâmetros:
        -----------
        horizonte : int
            Número de períodos à frente
        exog_futuro : np.ndarray
            Valores futuros das variáveis exógenas (horizonte x k)
        """
        if self.resultado is None:
            raise ValueError("Modelo não ajustado")
        
        if self._modelo is not None:
            # Usar statsmodels
            forecast = self._modelo.get_forecast(steps=horizonte, exog=exog_futuro)
            conf_int = forecast.conf_int(alpha=1 - nivel_confianca)
            
            return PrevisaoARIMAX(
                valores=forecast.predicted_mean.values,
                intervalo_inferior=conf_int.iloc[:, 0].values,
                intervalo_superior=conf_int.iloc[:, 1].values,
                nivel_confianca=nivel_confianca
            )
        
        # Previsão manual
        params = self.resultado.parametros
        previsoes = np.zeros(horizonte)
        
        y = self._serie_original
        residuos = self.resultado.residuos
        
        for h in range(horizonte):
            pred = params.constante + np.dot(exog_futuro[h], params.exog_coefs)
            for i, ar in enumerate(params.ar):
                if h - i - 1 >= 0:
                    pred += ar * previsoes[h - i - 1]
                elif len(y) + h - i - 1 >= 0:
                    pred += ar * y[len(y) + h - i - 1]
            previsoes[h] = pred
        
        # Intervalos de confiança
        z = stats.norm.ppf((1 + nivel_confianca) / 2)
        std = np.sqrt(params.variancia)
        erro = z * std * np.sqrt(np.arange(1, horizonte + 1))
        
        return PrevisaoARIMAX(
            valores=previsoes,
            intervalo_inferior=previsoes - erro,
            intervalo_superior=previsoes + erro,
            nivel_confianca=nivel_confianca
        )
    
    def importancia_variaveis(self) -> pd.DataFrame:
        """Retorna importância das variáveis exógenas."""
        if self.resultado is None:
            raise ValueError("Modelo não ajustado")
        
        coefs = self.resultado.parametros.exog_coefs
        abs_coefs = np.abs(coefs)
        importancia = abs_coefs / np.sum(abs_coefs) * 100
        
        return pd.DataFrame({
            'Variavel': self.nomes_exog,
            'Coeficiente': coefs,
            'Importancia_%': importancia
        }).sort_values('Importancia_%', ascending=False)

class SeletorVariaveisExogenas:
    """Seleção de variáveis exógenas por stepwise."""
    
    def __init__(self, criterio: str = 'aic', max_vars: int = 10):
        self.criterio = criterio
        self.max_vars = max_vars
    
    def selecionar(self, y: np.ndarray, exog: np.ndarray, 
                   nomes: List[str], ordem: OrdemARIMA) -> List[str]:
        """Seleção forward stepwise."""
        selecionadas = []
        restantes = list(range(exog.shape[1]))
        melhor_crit = np.inf
        
        while len(selecionadas) < self.max_vars and restantes:
            melhor_var = None
            melhor_crit_iter = melhor_crit
            
            for var in restantes:
                vars_teste = selecionadas + [var]
                exog_teste = exog[:, vars_teste]
                
                try:
                    modelo = ModeloARIMAX(ordem)
                    resultado = modelo.ajustar(y, exog_teste)
                    
                    crit = resultado.aic if self.criterio == 'aic' else resultado.bic
                    
                    if crit < melhor_crit_iter:
                        melhor_crit_iter = crit
                        melhor_var = var
                except:
                    continue
            
            if melhor_var is not None and melhor_crit_iter < melhor_crit:
                selecionadas.append(melhor_var)
                restantes.remove(melhor_var)
                melhor_crit = melhor_crit_iter
            else:
                break
        
        return [nomes[i] for i in selecionadas]

if __name__ == "__main__":
    np.random.seed(42)
    n = 500
    
    # Variáveis exógenas
    selic = np.random.randn(n).cumsum() + 10
    vix = np.random.randn(n).cumsum() + 20
    exog = np.column_stack([selic, vix])
    
    # Variável dependente (câmbio)
    cambio = 0.02 * selic + 0.01 * vix + np.random.randn(n).cumsum() * 0.1 + 5
    
    modelo = ModeloARIMAX(OrdemARIMA(2, 1, 1), nomes_exog=['selic', 'vix'])
    resultado = modelo.ajustar(cambio, exog)
    
    print(f"Ordem: {resultado.parametros.ordem}")
    print(f"AR: {resultado.parametros.ar}")
    print(f"Coeficientes exógenos: {dict(zip(modelo.nomes_exog, resultado.parametros.exog_coefs))}")
    print(f"R²: {resultado.r_quadrado:.4f}")
    print(f"AIC: {resultado.aic:.2f}")
    
    # Importância
    print("\nImportância das variáveis:")
    print(modelo.importancia_variaveis())
    
    # Previsão
    exog_futuro = np.column_stack([selic[-10:] + 0.1, vix[-10:] + 0.5])
    previsao = modelo.prever(10, exog_futuro)
    print(f"\nPrevisão: {previsao.valores[:5]}")
