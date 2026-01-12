#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo 16: Testes de Cointegração
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, NamedTuple
from dataclasses import dataclass
from scipy import stats
import warnings

class ResultadoJohansen(NamedTuple):
    rank: int
    estatisticas_trace: np.ndarray
    valores_criticos_trace: np.ndarray
    estatisticas_max_eig: np.ndarray
    valores_criticos_max_eig: np.ndarray
    autovetores: np.ndarray
    autovalores: np.ndarray
    vetores_cointegracao: np.ndarray
    conclusao: str

class ResultadoEngleGranger(NamedTuple):
    estatistica: float
    p_valor: float
    valores_criticos: Dict[str, float]
    residuos: np.ndarray
    coeficientes: np.ndarray
    cointegracao: bool
    conclusao: str

class ResultadoCausalidadeGranger(NamedTuple):
    estatistica_f: float
    p_valor: float
    graus_liberdade: Tuple[int, int]
    lags: int
    causalidade: bool
    variavel_causa: str
    variavel_efeito: str

class TesteJohansen:
    """Teste de cointegração de Johansen."""
    
    # Valores críticos aproximados para teste trace (90%, 95%, 99%)
    VALORES_CRITICOS_TRACE = {
        1: [2.69, 3.84, 6.51],
        2: [13.33, 15.41, 20.04],
        3: [26.79, 29.68, 35.65],
        4: [43.95, 47.21, 54.46],
        5: [64.84, 68.52, 76.07]
    }
    
    def __init__(self, tipo_deterministica: str = 'ci', max_lags: int = 12):
        self.tipo_deterministica = tipo_deterministica
        self.max_lags = max_lags
    
    def executar(self, dados: np.ndarray, alfa: float = 0.05) -> ResultadoJohansen:
        """Executa teste de Johansen."""
        try:
            from statsmodels.tsa.vector_ar.vecm import coint_johansen
            
            det_order_map = {'n': -1, 'c': 0, 'lo': 0, 'li': 1, 'ci': 1}
            det_order = det_order_map.get(self.tipo_deterministica, 0)
            
            resultado = coint_johansen(dados, det_order=det_order, k_ar_diff=self.max_lags)
            
            trace_stats = resultado.lr1
            trace_crit = resultado.cvt
            max_eig_stats = resultado.lr2
            max_eig_crit = resultado.cvm
            
            # Determinar rank de cointegração
            rank = 0
            for i in range(len(trace_stats)):
                if trace_stats[i] > trace_crit[i, 1]:  # 95%
                    rank += 1
                else:
                    break
            
            conclusao = f"Rank de cointegração: {rank}. "
            if rank == 0:
                conclusao += "Não há cointegração."
            elif rank == dados.shape[1]:
                conclusao += "Sistema totalmente cointegrado."
            else:
                conclusao += f"Há {rank} relação(ões) de cointegração."
            
            return ResultadoJohansen(
                rank=rank,
                estatisticas_trace=trace_stats,
                valores_criticos_trace=trace_crit,
                estatisticas_max_eig=max_eig_stats,
                valores_criticos_max_eig=max_eig_crit,
                autovetores=resultado.evec,
                autovalores=resultado.eig,
                vetores_cointegracao=resultado.evec[:, :rank] if rank > 0 else np.array([]),
                conclusao=conclusao
            )
        except ImportError:
            return self._johansen_manual(dados, alfa)
    
    def _johansen_manual(self, dados: np.ndarray, alfa: float) -> ResultadoJohansen:
        """Implementação simplificada de Johansen."""
        n, k = dados.shape
        
        # Diferenças
        dy = np.diff(dados, axis=0)
        y_lag = dados[:-1]
        
        # Regressão para obter resíduos
        from scipy.linalg import lstsq
        
        # Momento matrices
        S00 = np.cov(dy.T)
        S11 = np.cov(y_lag.T)
        S01 = np.cov(dy.T, y_lag.T)[:k, k:]
        
        # Eigenvalue problem
        try:
            mat = np.linalg.solve(S11, S01.T) @ np.linalg.solve(S00, S01)
            autovalores, autovetores = np.linalg.eig(mat)
        except:
            autovalores = np.zeros(k)
            autovetores = np.eye(k)
        
        autovalores = np.real(autovalores)
        idx = np.argsort(autovalores)[::-1]
        autovalores = autovalores[idx]
        autovetores = np.real(autovetores[:, idx])
        
        # Estatísticas trace
        trace_stats = np.zeros(k)
        for r in range(k):
            trace_stats[r] = -n * np.sum(np.log(1 - autovalores[r:]))
        
        # Valores críticos aproximados
        trace_crit = np.zeros((k, 3))
        for i in range(k):
            if i + 1 in self.VALORES_CRITICOS_TRACE:
                trace_crit[i] = self.VALORES_CRITICOS_TRACE[i + 1]
        
        rank = sum(1 for i in range(k) if trace_stats[i] > trace_crit[i, 1])
        
        return ResultadoJohansen(
            rank=rank,
            estatisticas_trace=trace_stats,
            valores_criticos_trace=trace_crit,
            estatisticas_max_eig=trace_stats,
            valores_criticos_max_eig=trace_crit,
            autovetores=autovetores,
            autovalores=autovalores,
            vetores_cointegracao=autovetores[:, :rank] if rank > 0 else np.array([]),
            conclusao=f"Rank aproximado: {rank}"
        )

class TesteEngleGranger:
    """Teste de cointegração de Engle-Granger."""
    
    def __init__(self):
        pass
    
    def executar(self, y: np.ndarray, x: np.ndarray, alfa: float = 0.05) -> ResultadoEngleGranger:
        """Executa teste de Engle-Granger."""
        # Passo 1: Regressão de longo prazo
        X = np.column_stack([np.ones(len(x)), x])
        coefs, residuals, rank, s = np.linalg.lstsq(X, y, rcond=None)
        
        residuos = y - X @ coefs
        
        # Passo 2: Teste ADF nos resíduos
        try:
            from statsmodels.tsa.stattools import adfuller
            adf_result = adfuller(residuos, regression='nc')
            estatistica, p_valor = adf_result[0], adf_result[1]
            criticos = adf_result[4]
        except ImportError:
            # ADF simplificado
            from testes_estacionariedade import TesteADF
            teste = TesteADF(tipo_regressao='nc')
            res = teste.executar(residuos, alfa)
            estatistica = res.estatistica
            p_valor = res.p_valor
            criticos = res.valores_criticos
        
        cointegracao = p_valor < alfa
        
        conclusao = f"{'Há' if cointegracao else 'Não há'} cointegração (p={p_valor:.4f})"
        
        return ResultadoEngleGranger(
            estatistica=float(estatistica),
            p_valor=float(p_valor),
            valores_criticos=criticos,
            residuos=residuos,
            coeficientes=coefs,
            cointegracao=cointegracao,
            conclusao=conclusao
        )

class TesteCausalidadeGranger:
    """Teste de causalidade de Granger."""
    
    def __init__(self, max_lags: int = 12):
        self.max_lags = max_lags
    
    def executar(self, y: np.ndarray, x: np.ndarray, lags: int = None,
                 nome_y: str = "Y", nome_x: str = "X") -> ResultadoCausalidadeGranger:
        """Testa se X Granger-causa Y."""
        if lags is None:
            lags = self._selecionar_lags(y, x)
        
        n = len(y)
        
        # Modelo restrito: y_t = a + sum(b_i * y_{t-i})
        Y_restrito = y[lags:]
        X_restrito = np.column_stack([np.ones(n - lags)] + [y[lags-i-1:n-i-1] for i in range(lags)])
        
        coef_r, res_r, _, _ = np.linalg.lstsq(X_restrito, Y_restrito, rcond=None)
        ssr_restrito = np.sum((Y_restrito - X_restrito @ coef_r) ** 2)
        
        # Modelo irrestrito: y_t = a + sum(b_i * y_{t-i}) + sum(c_i * x_{t-i})
        X_irrestrito = np.column_stack([X_restrito] + [x[lags-i-1:n-i-1] for i in range(lags)])
        
        coef_u, res_u, _, _ = np.linalg.lstsq(X_irrestrito, Y_restrito, rcond=None)
        ssr_irrestrito = np.sum((Y_restrito - X_irrestrito @ coef_u) ** 2)
        
        # Estatística F
        df1 = lags
        df2 = n - lags - 2 * lags - 1
        
        if ssr_irrestrito > 0 and df2 > 0:
            f_stat = ((ssr_restrito - ssr_irrestrito) / df1) / (ssr_irrestrito / df2)
            p_valor = 1 - stats.f.cdf(f_stat, df1, df2)
        else:
            f_stat = 0.0
            p_valor = 1.0
        
        causalidade = p_valor < 0.05
        
        return ResultadoCausalidadeGranger(
            estatistica_f=float(f_stat),
            p_valor=float(p_valor),
            graus_liberdade=(df1, df2),
            lags=lags,
            causalidade=causalidade,
            variavel_causa=nome_x,
            variavel_efeito=nome_y
        )
    
    def _selecionar_lags(self, y: np.ndarray, x: np.ndarray) -> int:
        """Seleciona número de lags por AIC."""
        melhor_aic = np.inf
        melhor_lag = 1
        
        for lag in range(1, min(self.max_lags + 1, len(y) // 4)):
            n = len(y) - lag
            Y = y[lag:]
            X = np.column_stack([np.ones(n)] + 
                               [y[lag-i-1:len(y)-i-1] for i in range(lag)] +
                               [x[lag-i-1:len(x)-i-1] for i in range(lag)])
            
            try:
                coef, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
                ssr = np.sum((Y - X @ coef) ** 2)
                k = X.shape[1]
                aic = n * np.log(ssr / n) + 2 * k
                
                if aic < melhor_aic:
                    melhor_aic = aic
                    melhor_lag = lag
            except:
                continue
        
        return melhor_lag

class AnalisadorCointegracao:
    """Analisador completo de cointegração."""
    
    def __init__(self, alfa: float = 0.05):
        self.alfa = alfa
        self.johansen = TesteJohansen()
        self.engle_granger = TesteEngleGranger()
        self.granger = TesteCausalidadeGranger()
    
    def analisar(self, df: pd.DataFrame) -> Dict:
        """Analisa cointegração entre variáveis."""
        resultados = {
            'johansen': None,
            'pares_cointegracao': [],
            'causalidade': []
        }
        
        dados = df.dropna().values
        colunas = df.columns.tolist()
        
        # Johansen multivariado
        if dados.shape[1] >= 2:
            resultados['johansen'] = self.johansen.executar(dados, self.alfa)
        
        # Engle-Granger para cada par
        for i in range(len(colunas)):
            for j in range(i + 1, len(colunas)):
                eg = self.engle_granger.executar(dados[:, i], dados[:, j], self.alfa)
                if eg.cointegracao:
                    resultados['pares_cointegracao'].append({
                        'par': (colunas[i], colunas[j]),
                        'estatistica': eg.estatistica,
                        'p_valor': eg.p_valor
                    })
        
        # Causalidade de Granger
        for i in range(len(colunas)):
            for j in range(len(colunas)):
                if i != j:
                    gc = self.granger.executar(dados[:, i], dados[:, j], 
                                               nome_y=colunas[i], nome_x=colunas[j])
                    if gc.causalidade:
                        resultados['causalidade'].append({
                            'causa': colunas[j],
                            'efeito': colunas[i],
                            'f_stat': gc.estatistica_f,
                            'p_valor': gc.p_valor
                        })
        
        return resultados

if __name__ == "__main__":
    np.random.seed(42)
    
    # Criar séries cointegradas
    n = 500
    e1 = np.random.randn(n) * 0.1
    e2 = np.random.randn(n) * 0.1
    
    x = np.cumsum(np.random.randn(n))
    y = 0.5 + 1.2 * x + e1.cumsum()  # Cointegradas
    z = np.cumsum(np.random.randn(n))  # Não cointegrada
    
    df = pd.DataFrame({'x': x, 'y': y, 'z': z})
    
    analisador = AnalisadorCointegracao()
    resultados = analisador.analisar(df)
    
    print("Teste de Johansen:")
    print(f"  Rank: {resultados['johansen'].rank}")
    print(f"  {resultados['johansen'].conclusao}")
    
    print("\nPares cointegrados (Engle-Granger):")
    for par in resultados['pares_cointegracao']:
        print(f"  {par['par']}: p-valor={par['p_valor']:.4f}")
    
    print("\nCausalidade de Granger:")
    for gc in resultados['causalidade']:
        print(f"  {gc['causa']} -> {gc['efeito']}: p-valor={gc['p_valor']:.4f}")
