#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo 28: Sistema de Backtesting
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Callable, Generator
from dataclasses import dataclass, field
from datetime import datetime
import time

from metricas import CalculadorMetricas, MetricasPrevisao

@dataclass
class ResultadoBacktest:
    data: datetime
    valor_real: float
    valor_previsto: float
    intervalo_inferior: float
    intervalo_superior: float
    horizonte: int

@dataclass
class RelatorioBacktest:
    modelo: str
    resultados: List[ResultadoBacktest]
    metricas: MetricasPrevisao
    metricas_por_horizonte: Dict[int, MetricasPrevisao]
    tempo_execucao: float
    configuracao: Dict

class Backtester:
    """Sistema de backtesting para modelos de previsão."""
    
    def __init__(self, tamanho_treino_inicial: int = 252,
                 passo_reajuste: int = 21,
                 horizonte_previsao: int = 1,
                 reajustar_modelo: bool = True):
        self.tamanho_treino_inicial = tamanho_treino_inicial
        self.passo_reajuste = passo_reajuste
        self.horizonte_previsao = horizonte_previsao
        self.reajustar_modelo = reajustar_modelo
    
    def executar(self, funcao_modelo: Callable, dados: np.ndarray,
                 exog: np.ndarray = None, modelo_nome: str = "modelo") -> RelatorioBacktest:
        """Executa backtesting rolling window."""
        inicio = time.perf_counter()
        resultados = []
        n = len(dados)
        
        print(f"Iniciando backtesting para {modelo_nome}...")
        
        for t in range(self.tamanho_treino_inicial, n - self.horizonte_previsao):
            deve_reajustar = (t - self.tamanho_treino_inicial) % self.passo_reajuste == 0
            
            if deve_reajustar or t == self.tamanho_treino_inicial:
                # Dados de treino
                y_treino = dados[:t]
                exog_treino = exog[:t] if exog is not None else None
                exog_futuro = exog[t:t+self.horizonte_previsao] if exog is not None else None
                
                try:
                    previsao, ic_inf, ic_sup = funcao_modelo(
                        y_treino, exog_treino, exog_futuro, self.horizonte_previsao
                    )
                except Exception as e:
                    # Fallback: usar último valor
                    previsao = np.full(self.horizonte_previsao, y_treino[-1])
                    ic_inf = previsao - np.std(y_treino)
                    ic_sup = previsao + np.std(y_treino)
            
            # Coletar resultado para horizonte 1
            for h in range(min(self.horizonte_previsao, n - t)):
                resultados.append(ResultadoBacktest(
                    data=datetime.now(),
                    valor_real=dados[t + h],
                    valor_previsto=previsao[h] if h < len(previsao) else previsao[-1],
                    intervalo_inferior=ic_inf[h] if h < len(ic_inf) else ic_inf[-1],
                    intervalo_superior=ic_sup[h] if h < len(ic_sup) else ic_sup[-1],
                    horizonte=h + 1
                ))
        
        tempo = time.perf_counter() - inicio
        
        # Calcular métricas
        y_real = np.array([r.valor_real for r in resultados])
        y_pred = np.array([r.valor_previsto for r in resultados])
        
        metricas = CalculadorMetricas.calcular_todas(y_real, y_pred)
        
        # Métricas por horizonte
        metricas_h = {}
        for h in range(1, self.horizonte_previsao + 1):
            mask = [r.horizonte == h for r in resultados]
            if sum(mask) > 0:
                y_r = y_real[mask]
                y_p = y_pred[mask]
                metricas_h[h] = CalculadorMetricas.calcular_todas(y_r, y_p)
        
        return RelatorioBacktest(
            modelo=modelo_nome,
            resultados=resultados,
            metricas=metricas,
            metricas_por_horizonte=metricas_h,
            tempo_execucao=tempo,
            configuracao={
                'treino_inicial': self.tamanho_treino_inicial,
                'passo_reajuste': self.passo_reajuste,
                'horizonte': self.horizonte_previsao
            }
        )

class BacktesterExpandingWindow:
    """Backtesting com janela expansiva."""
    
    def __init__(self, tamanho_inicial: int = 252, passo: int = 21, horizonte: int = 1):
        self.tamanho_inicial = tamanho_inicial
        self.passo = passo
        self.horizonte = horizonte
    
    def gerar_janelas(self, n: int) -> Generator[Tuple[int, int], None, None]:
        """Gera índices das janelas."""
        for fim_treino in range(self.tamanho_inicial, n - self.horizonte, self.passo):
            yield (0, fim_treino)
    
    def executar(self, funcao_modelo: Callable, dados: np.ndarray,
                 modelo_nome: str = "modelo") -> RelatorioBacktest:
        """Executa backtesting expanding window."""
        inicio = time.perf_counter()
        resultados = []
        n = len(dados)
        
        for inicio_treino, fim_treino in self.gerar_janelas(n):
            y_treino = dados[inicio_treino:fim_treino]
            
            try:
                previsao, ic_inf, ic_sup = funcao_modelo(y_treino, None, None, self.horizonte)
            except:
                previsao = np.full(self.horizonte, y_treino[-1])
                ic_inf = previsao - np.std(y_treino)
                ic_sup = previsao + np.std(y_treino)
            
            for h in range(min(self.horizonte, n - fim_treino)):
                resultados.append(ResultadoBacktest(
                    data=datetime.now(),
                    valor_real=dados[fim_treino + h],
                    valor_previsto=previsao[h] if h < len(previsao) else previsao[-1],
                    intervalo_inferior=ic_inf[h] if h < len(ic_inf) else ic_inf[-1],
                    intervalo_superior=ic_sup[h] if h < len(ic_sup) else ic_sup[-1],
                    horizonte=h + 1
                ))
        
        tempo = time.perf_counter() - inicio
        
        y_real = np.array([r.valor_real for r in resultados])
        y_pred = np.array([r.valor_previsto for r in resultados])
        metricas = CalculadorMetricas.calcular_todas(y_real, y_pred)
        
        return RelatorioBacktest(
            modelo=modelo_nome,
            resultados=resultados,
            metricas=metricas,
            metricas_por_horizonte={},
            tempo_execucao=tempo,
            configuracao={'tipo': 'expanding', 'inicial': self.tamanho_inicial}
        )

class ComparadorModelos:
    """Compara performance de múltiplos modelos em backtesting."""
    
    def __init__(self):
        self.relatorios: Dict[str, RelatorioBacktest] = {}
    
    def adicionar_relatorio(self, relatorio: RelatorioBacktest) -> None:
        self.relatorios[relatorio.modelo] = relatorio
    
    def tabela_comparativa(self) -> pd.DataFrame:
        """Gera tabela comparativa de métricas."""
        dados = []
        for nome, rel in self.relatorios.items():
            dados.append({
                'Modelo': nome,
                'RMSE': rel.metricas.rmse,
                'MAE': rel.metricas.mae,
                'MAPE': rel.metricas.mape,
                'R²': rel.metricas.r2,
                'Direção': rel.metricas.direcao,
                'Tempo (s)': rel.tempo_execucao
            })
        
        df = pd.DataFrame(dados)
        return df.sort_values('RMSE').reset_index(drop=True)
    
    def melhor_modelo(self, metrica: str = 'rmse') -> str:
        """Retorna nome do melhor modelo."""
        if not self.relatorios:
            return ""
        
        melhor = min(self.relatorios.items(),
                    key=lambda x: getattr(x[1].metricas, metrica, np.inf))
        return melhor[0]
    
    def ranking(self, metrica: str = 'rmse') -> Dict[str, int]:
        """Retorna ranking dos modelos."""
        ordenado = sorted(self.relatorios.items(),
                         key=lambda x: getattr(x[1].metricas, metrica, np.inf))
        return {nome: i+1 for i, (nome, _) in enumerate(ordenado)}

if __name__ == "__main__":
    np.random.seed(42)
    n = 500
    dados = np.cumsum(np.random.randn(n)) + 100
    
    # Função modelo simples (média móvel)
    def modelo_media_movel(y_treino, exog_treino, exog_futuro, horizonte):
        ultimo = y_treino[-1]
        mm = np.mean(y_treino[-21:])
        previsao = np.full(horizonte, 0.7 * ultimo + 0.3 * mm)
        std = np.std(y_treino[-63:])
        return previsao, previsao - 2*std, previsao + 2*std
    
    # Função modelo random walk
    def modelo_random_walk(y_treino, exog_treino, exog_futuro, horizonte):
        ultimo = y_treino[-1]
        previsao = np.full(horizonte, ultimo)
        std = np.std(np.diff(y_treino[-63:]))
        erro = 1.96 * std * np.sqrt(np.arange(1, horizonte + 1))
        return previsao, previsao - erro, previsao + erro
    
    # Executar backtesting
    backtester = Backtester(tamanho_treino_inicial=252, passo_reajuste=21, horizonte_previsao=5)
    
    rel1 = backtester.executar(modelo_media_movel, dados, modelo_nome="Media_Movel")
    rel2 = backtester.executar(modelo_random_walk, dados, modelo_nome="Random_Walk")
    
    # Comparar
    comparador = ComparadorModelos()
    comparador.adicionar_relatorio(rel1)
    comparador.adicionar_relatorio(rel2)
    
    print("Tabela comparativa:")
    print(comparador.tabela_comparativa())
    print(f"\nMelhor modelo: {comparador.melhor_modelo()}")
