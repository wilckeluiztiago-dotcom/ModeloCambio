#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo 15: Testes de Estacionariedade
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

class ResultadoADF(NamedTuple):
    estatistica: float
    p_valor: float
    lags_usados: int
    num_observacoes: int
    valores_criticos: Dict[str, float]
    rejeita_h0: bool
    conclusao: str

class ResultadoKPSS(NamedTuple):
    estatistica: float
    p_valor: float
    lags_usados: int
    valores_criticos: Dict[str, float]
    rejeita_h0: bool
    conclusao: str

class ResultadoPP(NamedTuple):
    estatistica: float
    p_valor: float
    lags_usados: int
    valores_criticos: Dict[str, float]
    rejeita_h0: bool
    conclusao: str

@dataclass
class ResultadoEstacionariedade:
    """Resultado consolidado de todos os testes."""
    serie: str
    adf: Optional[ResultadoADF]
    kpss: Optional[ResultadoKPSS]
    pp: Optional[ResultadoPP]
    ordem_integracao: int
    estacionaria: bool
    recomendacao: str

class TesteADF:
    """Teste Augmented Dickey-Fuller."""
    
    VALORES_CRITICOS = {
        'nc': {'1%': -2.58, '5%': -1.95, '10%': -1.62},
        'c': {'1%': -3.43, '5%': -2.86, '10%': -2.57},
        'ct': {'1%': -3.96, '5%': -3.41, '10%': -3.12}
    }
    
    def __init__(self, max_lags: int = None, tipo_regressao: str = 'c'):
        self.max_lags = max_lags
        self.tipo_regressao = tipo_regressao
    
    def executar(self, serie: np.ndarray, alfa: float = 0.05) -> ResultadoADF:
        """Executa teste ADF."""
        try:
            from statsmodels.tsa.stattools import adfuller
            resultado = adfuller(serie, maxlag=self.max_lags, regression=self.tipo_regressao, autolag='AIC')
            
            estatistica, p_valor, lags, nobs, criticos, icbest = resultado
            
            rejeita = p_valor < alfa
            if rejeita:
                conclusao = f"Série é estacionária (p={p_valor:.4f} < {alfa})"
            else:
                conclusao = f"Série NÃO é estacionária (p={p_valor:.4f} >= {alfa})"
            
            return ResultadoADF(
                estatistica=float(estatistica),
                p_valor=float(p_valor),
                lags_usados=int(lags),
                num_observacoes=int(nobs),
                valores_criticos=criticos,
                rejeita_h0=rejeita,
                conclusao=conclusao
            )
        except ImportError:
            return self._adf_manual(serie, alfa)
    
    def _adf_manual(self, serie: np.ndarray, alfa: float) -> ResultadoADF:
        """Implementação simplificada do ADF."""
        n = len(serie)
        y_diff = np.diff(serie)
        y_lag = serie[:-1]
        
        # Regressão: dy_t = phi * y_{t-1} + erro
        x = y_lag
        y = y_diff
        
        beta = np.sum(x * y) / np.sum(x ** 2)
        residuos = y - beta * x
        se = np.sqrt(np.sum(residuos ** 2) / (n - 2) / np.sum(x ** 2))
        t_stat = beta / se
        
        criticos = self.VALORES_CRITICOS[self.tipo_regressao]
        rejeita = t_stat < criticos['5%']
        p_valor = 0.01 if t_stat < criticos['1%'] else (0.05 if t_stat < criticos['5%'] else 0.10 if t_stat < criticos['10%'] else 0.50)
        
        return ResultadoADF(
            estatistica=float(t_stat),
            p_valor=p_valor,
            lags_usados=0,
            num_observacoes=n - 1,
            valores_criticos=criticos,
            rejeita_h0=rejeita,
            conclusao=f"Série {'é' if rejeita else 'NÃO é'} estacionária"
        )

class TesteKPSS:
    """Teste KPSS (Kwiatkowski-Phillips-Schmidt-Shin)."""
    
    VALORES_CRITICOS = {
        'c': {'10%': 0.347, '5%': 0.463, '2.5%': 0.574, '1%': 0.739},
        'ct': {'10%': 0.119, '5%': 0.146, '2.5%': 0.176, '1%': 0.216}
    }
    
    def __init__(self, tipo_regressao: str = 'c', num_lags: str = 'auto'):
        self.tipo_regressao = tipo_regressao
        self.num_lags = num_lags
    
    def executar(self, serie: np.ndarray, alfa: float = 0.05) -> ResultadoKPSS:
        """Executa teste KPSS."""
        try:
            from statsmodels.tsa.stattools import kpss
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                resultado = kpss(serie, regression=self.tipo_regressao, nlags=self.num_lags)
            
            estatistica, p_valor, lags, criticos = resultado
            
            rejeita = p_valor < alfa
            if rejeita:
                conclusao = f"Série NÃO é estacionária (KPSS p={p_valor:.4f})"
            else:
                conclusao = f"Série é estacionária (KPSS p={p_valor:.4f})"
            
            return ResultadoKPSS(
                estatistica=float(estatistica),
                p_valor=float(p_valor),
                lags_usados=int(lags),
                valores_criticos=criticos,
                rejeita_h0=rejeita,
                conclusao=conclusao
            )
        except ImportError:
            return self._kpss_manual(serie, alfa)
    
    def _kpss_manual(self, serie: np.ndarray, alfa: float) -> ResultadoKPSS:
        """Implementação simplificada do KPSS."""
        n = len(serie)
        residuos = serie - np.mean(serie)
        soma_parcial = np.cumsum(residuos)
        
        estatistica = np.sum(soma_parcial ** 2) / (n ** 2 * np.var(serie))
        
        criticos = self.VALORES_CRITICOS[self.tipo_regressao]
        rejeita = estatistica > criticos['5%']
        p_valor = 0.01 if estatistica > criticos['1%'] else (0.05 if estatistica > criticos['5%'] else 0.10)
        
        return ResultadoKPSS(
            estatistica=float(estatistica),
            p_valor=p_valor,
            lags_usados=int(np.sqrt(n)),
            valores_criticos=criticos,
            rejeita_h0=rejeita,
            conclusao=f"Série {'NÃO é' if rejeita else 'é'} estacionária"
        )

class TestePhillipsPerron:
    """Teste Phillips-Perron."""
    
    def __init__(self, tipo_regressao: str = 'c'):
        self.tipo_regressao = tipo_regressao
    
    def executar(self, serie: np.ndarray, alfa: float = 0.05) -> ResultadoPP:
        """Executa teste Phillips-Perron."""
        try:
            from arch.unitroot import PhillipsPerron
            pp = PhillipsPerron(serie, trend=self.tipo_regressao)
            
            return ResultadoPP(
                estatistica=float(pp.stat),
                p_valor=float(pp.pvalue),
                lags_usados=int(pp.lags),
                valores_criticos=pp.critical_values,
                rejeita_h0=pp.pvalue < alfa,
                conclusao=f"Série {'é' if pp.pvalue < alfa else 'NÃO é'} estacionária (PP)"
            )
        except ImportError:
            # Fallback para ADF se arch não disponível
            adf = TesteADF(tipo_regressao=self.tipo_regressao)
            res = adf.executar(serie, alfa)
            return ResultadoPP(
                estatistica=res.estatistica,
                p_valor=res.p_valor,
                lags_usados=res.lags_usados,
                valores_criticos=res.valores_criticos,
                rejeita_h0=res.rejeita_h0,
                conclusao=res.conclusao.replace("ADF", "PP")
            )

class AnalisadorEstacionariedade:
    """Analisador completo de estacionariedade."""
    
    def __init__(self, alfa: float = 0.05, max_diferenciacoes: int = 2):
        self.alfa = alfa
        self.max_diferenciacoes = max_diferenciacoes
        self.teste_adf = TesteADF()
        self.teste_kpss = TesteKPSS()
        self.teste_pp = TestePhillipsPerron()
    
    def analisar(self, serie: np.ndarray, nome: str = "serie") -> ResultadoEstacionariedade:
        """Analisa estacionariedade com múltiplos testes."""
        adf_result = self.teste_adf.executar(serie, self.alfa)
        kpss_result = self.teste_kpss.executar(serie, self.alfa)
        pp_result = self.teste_pp.executar(serie, self.alfa)
        
        adf_estacionaria = adf_result.rejeita_h0
        kpss_estacionaria = not kpss_result.rejeita_h0
        pp_estacionaria = pp_result.rejeita_h0
        
        votos = sum([adf_estacionaria, kpss_estacionaria, pp_estacionaria])
        estacionaria = votos >= 2
        
        ordem = self._determinar_ordem_integracao(serie)
        
        if estacionaria:
            recomendacao = "Série estacionária. Pode usar diretamente em modelos."
        else:
            recomendacao = f"Série não estacionária. Recomendado diferenciação de ordem {ordem}."
        
        return ResultadoEstacionariedade(
            serie=nome,
            adf=adf_result,
            kpss=kpss_result,
            pp=pp_result,
            ordem_integracao=ordem,
            estacionaria=estacionaria,
            recomendacao=recomendacao
        )
    
    def _determinar_ordem_integracao(self, serie: np.ndarray) -> int:
        """Determina ordem de integração necessária."""
        for d in range(self.max_diferenciacoes + 1):
            if d > 0:
                serie_diff = np.diff(serie, n=d)
            else:
                serie_diff = serie
            
            adf = self.teste_adf.executar(serie_diff, self.alfa)
            if adf.rejeita_h0:
                return d
        
        return self.max_diferenciacoes
    
    def analisar_dataframe(self, df: pd.DataFrame) -> Dict[str, ResultadoEstacionariedade]:
        """Analisa estacionariedade de todas as colunas."""
        resultados = {}
        for coluna in df.columns:
            serie = df[coluna].dropna().values
            if len(serie) >= 30:
                resultados[coluna] = self.analisar(serie, coluna)
        return resultados
    
    def resumo(self, df: pd.DataFrame) -> pd.DataFrame:
        """Gera resumo dos testes."""
        resultados = self.analisar_dataframe(df)
        
        dados = []
        for nome, res in resultados.items():
            dados.append({
                'Variavel': nome,
                'ADF_stat': res.adf.estatistica if res.adf else np.nan,
                'ADF_pval': res.adf.p_valor if res.adf else np.nan,
                'KPSS_stat': res.kpss.estatistica if res.kpss else np.nan,
                'KPSS_pval': res.kpss.p_valor if res.kpss else np.nan,
                'Ordem_I': res.ordem_integracao,
                'Estacionaria': res.estacionaria
            })
        
        return pd.DataFrame(dados)

if __name__ == "__main__":
    np.random.seed(42)
    
    # Série estacionária
    serie_estacionaria = np.random.randn(500)
    
    # Série com tendência (não estacionária)
    serie_tendencia = np.cumsum(np.random.randn(500))
    
    analisador = AnalisadorEstacionariedade()
    
    print("Análise de série estacionária:")
    res1 = analisador.analisar(serie_estacionaria, "estacionaria")
    print(f"  ADF p-valor: {res1.adf.p_valor:.4f}")
    print(f"  KPSS p-valor: {res1.kpss.p_valor:.4f}")
    print(f"  Conclusão: {res1.recomendacao}")
    
    print("\nAnálise de série com tendência:")
    res2 = analisador.analisar(serie_tendencia, "tendencia")
    print(f"  ADF p-valor: {res2.adf.p_valor:.4f}")
    print(f"  KPSS p-valor: {res2.kpss.p_valor:.4f}")
    print(f"  Ordem de integração: {res2.ordem_integracao}")
    print(f"  Conclusão: {res2.recomendacao}")
