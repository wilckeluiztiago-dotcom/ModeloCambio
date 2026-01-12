#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo 22: Modelo Híbrido ARIMAX/VECM
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026

Combinação de modelos:
ŷₜ₊ₕ = w₁·ŷ_ARIMAX + w₂·ŷ_VECM + w₃·σ_GARCH

Onde os pesos são otimizados para minimizar o erro de previsão.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
from scipy.optimize import minimize
from scipy import stats
from enum import Enum, auto

from arima import OrdemARIMA
from arimax import ModeloARIMAX
from vecm import ModeloVECM
from garch import ModeloGARCH, TipoGARCH

class MetodoCombinacao(Enum):
    MEDIA_SIMPLES = auto()
    PESOS_FIXOS = auto()
    PESOS_OTIMIZADOS = auto()
    PESOS_BAYESIANOS = auto()
    STACKING = auto()

@dataclass
class PesosModelo:
    arimax: float
    vecm: float
    garch: float
    
    def normalizar(self) -> 'PesosModelo':
        total = self.arimax + self.vecm + self.garch
        if total > 0:
            return PesosModelo(
                arimax=self.arimax / total,
                vecm=self.vecm / total,
                garch=self.garch / total
            )
        return PesosModelo(1/3, 1/3, 1/3)

@dataclass
class ResultadoHibrido:
    previsao: np.ndarray
    previsao_arimax: np.ndarray
    previsao_vecm: np.ndarray
    volatilidade_garch: np.ndarray
    intervalos: Tuple[np.ndarray, np.ndarray]
    pesos_finais: PesosModelo
    metricas_individuais: Dict[str, Dict[str, float]]

class OtimizadorPesos:
    """Otimizador de pesos para combinação de modelos."""
    
    def __init__(self, metodo: str = 'mse'):
        self.metodo = metodo
    
    def otimizar(self, previsoes: Dict[str, np.ndarray], 
                 valores_reais: np.ndarray) -> PesosModelo:
        """Otimiza pesos minimizando erro de combinação."""
        nomes = list(previsoes.keys())
        n_modelos = len(nomes)
        
        def erro_combinacao(pesos):
            pesos_norm = pesos / np.sum(pesos)
            combinada = sum(p * previsoes[n] for p, n in zip(pesos_norm, nomes))
            
            if self.metodo == 'mse':
                return np.mean((combinada - valores_reais) ** 2)
            elif self.metodo == 'mae':
                return np.mean(np.abs(combinada - valores_reais))
            else:
                return np.mean((combinada - valores_reais) ** 2)
        
        x0 = np.ones(n_modelos) / n_modelos
        bounds = [(0.01, 0.99)] * n_modelos
        constraints = {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}
        
        result = minimize(erro_combinacao, x0, method='SLSQP', 
                         bounds=bounds, constraints=constraints)
        
        pesos_opt = result.x / np.sum(result.x)
        
        return PesosModelo(
            arimax=pesos_opt[0] if 'arimax' in nomes else 0,
            vecm=pesos_opt[1] if 'vecm' in nomes else 0,
            garch=pesos_opt[2] if len(pesos_opt) > 2 else 0
        )

class ModeloHibrido:
    """
    Modelo Híbrido ARIMAX/VECM/GARCH.
    
    Combina previsões de nível (ARIMAX, VECM) com modelagem de volatilidade (GARCH).
    """
    
    def __init__(self, 
                 ordem_arimax: OrdemARIMA = None,
                 rank_vecm: int = 1,
                 lags_vecm: int = 2,
                 ordem_garch: Tuple[int, int] = (1, 1),
                 metodo_combinacao: MetodoCombinacao = MetodoCombinacao.PESOS_OTIMIZADOS,
                 pesos_iniciais: PesosModelo = None):
        
        self.ordem_arimax = ordem_arimax or OrdemARIMA(2, 1, 1)
        self.rank_vecm = rank_vecm
        self.lags_vecm = lags_vecm
        self.ordem_garch = ordem_garch
        self.metodo_combinacao = metodo_combinacao
        self.pesos = pesos_iniciais or PesosModelo(0.4, 0.4, 0.2)
        
        self.modelo_arimax: Optional[ModeloARIMAX] = None
        self.modelo_vecm: Optional[ModeloVECM] = None
        self.modelo_garch: Optional[ModeloGARCH] = None
        
        self._ajustado = False
        self._dados_y = None
        self._dados_exog = None
        self._dados_multi = None
        self._nomes_exog = None
    
    def ajustar(self, y: np.ndarray, exog: np.ndarray = None,
                dados_multivariados: np.ndarray = None,
                nomes_exog: List[str] = None,
                nomes_multi: List[str] = None) -> Dict[str, any]:
        """
        Ajusta todos os modelos componentes.
        
        Parâmetros:
        -----------
        y : np.ndarray
            Variável alvo (taxa de câmbio)
        exog : np.ndarray
            Variáveis exógenas para ARIMAX
        dados_multivariados : np.ndarray
            Dados multivariados para VECM (inclui y)
        """
        self._dados_y = y.copy()
        self._dados_exog = exog.copy() if exog is not None else None
        self._dados_multi = dados_multivariados.copy() if dados_multivariados is not None else None
        self._nomes_exog = nomes_exog
        
        resultados = {}
        
        # 1. Ajustar ARIMAX
        print("Ajustando ARIMAX...")
        self.modelo_arimax = ModeloARIMAX(self.ordem_arimax, nomes_exog)
        if exog is not None:
            resultado_arimax = self.modelo_arimax.ajustar(y, exog, nomes_exog)
            resultados['arimax'] = {
                'aic': resultado_arimax.aic,
                'bic': resultado_arimax.bic,
                'r2': resultado_arimax.r_quadrado
            }
        
        # 2. Ajustar VECM
        print("Ajustando VECM...")
        if dados_multivariados is not None and dados_multivariados.shape[1] >= 2:
            self.modelo_vecm = ModeloVECM(self.rank_vecm, self.lags_vecm)
            resultado_vecm = self.modelo_vecm.ajustar(dados_multivariados, nomes_multi)
            resultados['vecm'] = {
                'aic': resultado_vecm.aic,
                'bic': resultado_vecm.bic,
                'rank': resultado_vecm.parametros.rank
            }
        
        # 3. Ajustar GARCH nos retornos
        print("Ajustando GARCH...")
        retornos = np.diff(np.log(y))
        self.modelo_garch = ModeloGARCH(self.ordem_garch[0], self.ordem_garch[1])
        resultado_garch = self.modelo_garch.ajustar(retornos)
        resultados['garch'] = {
            'aic': resultado_garch.aic,
            'bic': resultado_garch.bic,
            'persistencia': resultado_garch.persistencia
        }
        
        # 4. Otimizar pesos se necessário
        if self.metodo_combinacao == MetodoCombinacao.PESOS_OTIMIZADOS:
            print("Otimizando pesos...")
            self._otimizar_pesos_insample()
        
        self._ajustado = True
        
        print(f"\nModelo híbrido ajustado com pesos:")
        print(f"  ARIMAX: {self.pesos.arimax:.3f}")
        print(f"  VECM: {self.pesos.vecm:.3f}")
        print(f"  GARCH: {self.pesos.garch:.3f}")
        
        return resultados
    
    def _otimizar_pesos_insample(self, janela_validacao: int = 63):
        """Otimiza pesos usando validação in-sample."""
        y = self._dados_y
        n = len(y)
        
        if n < janela_validacao + 30:
            return
        
        # Gerar previsões in-sample
        inicio_val = n - janela_validacao
        previsoes = {'arimax': [], 'vecm': []}
        reais = []
        
        for t in range(inicio_val, n - 1):
            # ARIMAX
            if self.modelo_arimax.resultado is not None:
                try:
                    exog_fut = self._dados_exog[t:t+1] if self._dados_exog is not None else np.zeros((1, 1))
                    prev_arimax = self.modelo_arimax.prever(1, exog_fut)
                    previsoes['arimax'].append(prev_arimax.valores[0])
                except:
                    previsoes['arimax'].append(y[t])
            else:
                previsoes['arimax'].append(y[t])
            
            # VECM
            if self.modelo_vecm is not None and self.modelo_vecm.resultado is not None:
                try:
                    prev_vecm = self.modelo_vecm.prever(1)
                    previsoes['vecm'].append(prev_vecm.valores[0, 0])
                except:
                    previsoes['vecm'].append(y[t])
            else:
                previsoes['vecm'].append(y[t])
            
            reais.append(y[t + 1])
        
        previsoes_arr = {k: np.array(v) for k, v in previsoes.items()}
        reais_arr = np.array(reais)
        
        otimizador = OtimizadorPesos()
        pesos_opt = otimizador.otimizar(previsoes_arr, reais_arr)
        
        # Manter peso do GARCH separado
        self.pesos = PesosModelo(
            arimax=pesos_opt.arimax * 0.8,
            vecm=pesos_opt.vecm * 0.8,
            garch=0.2
        ).normalizar()
    
    def prever(self, horizonte: int, exog_futuro: np.ndarray = None,
               nivel_confianca: float = 0.95) -> ResultadoHibrido:
        """Gera previsões combinadas."""
        if not self._ajustado:
            raise ValueError("Modelo não ajustado")
        
        # Previsões ARIMAX
        prev_arimax = np.zeros(horizonte)
        if self.modelo_arimax.resultado is not None and exog_futuro is not None:
            try:
                resultado = self.modelo_arimax.prever(horizonte, exog_futuro, nivel_confianca)
                prev_arimax = resultado.valores
            except:
                prev_arimax = np.full(horizonte, self._dados_y[-1])
        else:
            prev_arimax = np.full(horizonte, self._dados_y[-1])
        
        # Previsões VECM
        prev_vecm = np.zeros(horizonte)
        if self.modelo_vecm is not None and self.modelo_vecm.resultado is not None:
            try:
                resultado = self.modelo_vecm.prever(horizonte, nivel_confianca)
                prev_vecm = resultado.valores[:, 0]
            except:
                prev_vecm = np.full(horizonte, self._dados_y[-1])
        else:
            prev_vecm = np.full(horizonte, self._dados_y[-1])
        
        # Previsão de volatilidade GARCH
        vol_garch = np.zeros(horizonte)
        if self.modelo_garch.resultado is not None:
            try:
                resultado = self.modelo_garch.prever(horizonte)
                vol_garch = resultado.volatilidade
            except:
                vol_garch = np.std(np.diff(self._dados_y)) * np.ones(horizonte)
        
        # Combinação ponderada
        previsao_combinada = (
            self.pesos.arimax * prev_arimax +
            self.pesos.vecm * prev_vecm
        )
        
        # Intervalos de confiança incorporando GARCH
        z = stats.norm.ppf((1 + nivel_confianca) / 2)
        ultimo_preco = self._dados_y[-1]
        
        # Converter volatilidade de retorno para preço
        vol_preco = vol_garch * ultimo_preco
        erro_crescente = z * vol_preco * np.sqrt(np.arange(1, horizonte + 1))
        
        intervalo_inf = previsao_combinada - erro_crescente
        intervalo_sup = previsao_combinada + erro_crescente
        
        return ResultadoHibrido(
            previsao=previsao_combinada,
            previsao_arimax=prev_arimax,
            previsao_vecm=prev_vecm,
            volatilidade_garch=vol_garch,
            intervalos=(intervalo_inf, intervalo_sup),
            pesos_finais=self.pesos,
            metricas_individuais={}
        )
    
    def atualizar_pesos(self, novos_pesos: PesosModelo) -> None:
        """Atualiza pesos do modelo."""
        self.pesos = novos_pesos.normalizar()
    
    def resumo(self) -> Dict:
        """Retorna resumo do modelo híbrido."""
        resumo = {
            'ajustado': self._ajustado,
            'pesos': {
                'arimax': self.pesos.arimax,
                'vecm': self.pesos.vecm,
                'garch': self.pesos.garch
            },
            'configuracao': {
                'ordem_arimax': self.ordem_arimax,
                'rank_vecm': self.rank_vecm,
                'lags_vecm': self.lags_vecm,
                'ordem_garch': self.ordem_garch
            }
        }
        
        if self._ajustado:
            resumo['metricas'] = {}
            if self.modelo_arimax.resultado:
                resumo['metricas']['arimax_aic'] = self.modelo_arimax.resultado.aic
            if self.modelo_vecm and self.modelo_vecm.resultado:
                resumo['metricas']['vecm_aic'] = self.modelo_vecm.resultado.aic
            if self.modelo_garch.resultado:
                resumo['metricas']['garch_aic'] = self.modelo_garch.resultado.aic
        
        return resumo

if __name__ == "__main__":
    np.random.seed(42)
    n = 500
    
    # Simular dados
    selic = np.random.randn(n).cumsum() + 10
    vix = np.random.randn(n).cumsum() + 20
    exog = np.column_stack([selic, vix])
    
    # Simular câmbio com volatilidade estocástica
    vol = 0.02 * (1 + 0.5 * np.sin(np.arange(n) / 50))
    cambio = 5.0 + 0.01 * selic + 0.005 * vix + np.random.randn(n).cumsum() * vol
    
    # Dados multivariados para VECM
    dados_multi = np.column_stack([cambio, selic, vix])
    
    # Criar e ajustar modelo híbrido
    modelo = ModeloHibrido(
        ordem_arimax=OrdemARIMA(2, 1, 1),
        rank_vecm=1,
        ordem_garch=(1, 1)
    )
    
    resultados = modelo.ajustar(
        cambio, exog, dados_multi,
        nomes_exog=['selic', 'vix'],
        nomes_multi=['cambio', 'selic', 'vix']
    )
    
    print("\nResultados do ajuste:")
    for modelo_nome, metricas in resultados.items():
        print(f"  {modelo_nome}: {metricas}")
    
    # Previsão
    exog_futuro = np.column_stack([selic[-30:] + 0.1, vix[-30:] + 0.2])
    previsao = modelo.prever(30, exog_futuro)
    
    print(f"\nPrevisão (5 primeiros):")
    print(f"  Combinada: {previsao.previsao[:5]}")
    print(f"  ARIMAX: {previsao.previsao_arimax[:5]}")
    print(f"  VECM: {previsao.previsao_vecm[:5]}")
    print(f"\nVolatilidade prevista: {previsao.volatilidade_garch[:5]}")
