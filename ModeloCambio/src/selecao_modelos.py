#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo de Seleção de Modelos
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Callable, Any
from dataclasses import dataclass
from scipy import stats

@dataclass
class ModeloCanditado:
    nome: str
    funcao_treino: Callable
    funcao_previsao: Callable
    hiperparametros: Dict

@dataclass
class ResultadoAvaliacao:
    nome: str
    metricas: Dict[str, float]
    tempo_treino: float
    tempo_previsao: float

@dataclass
class ResultadoSelecao:
    melhor_modelo: str
    rankings: Dict[str, int]
    avaliacoes: Dict[str, ResultadoAvaliacao]
    criterio: str

class CriterioInformacao:
    """Critérios de informação para seleção de modelos."""
    
    @staticmethod
    def aic(n: int, k: int, log_lik: float) -> float:
        """Akaike Information Criterion."""
        return 2 * k - 2 * log_lik
    
    @staticmethod
    def aic_corrigido(n: int, k: int, log_lik: float) -> float:
        """AIC corrigido para amostras pequenas."""
        aic = 2 * k - 2 * log_lik
        correcao = (2 * k * (k + 1)) / (n - k - 1) if n > k + 1 else 0
        return aic + correcao
    
    @staticmethod
    def bic(n: int, k: int, log_lik: float) -> float:
        """Bayesian Information Criterion."""
        return k * np.log(n) - 2 * log_lik
    
    @staticmethod
    def hqic(n: int, k: int, log_lik: float) -> float:
        """Hannan-Quinn Information Criterion."""
        return 2 * k * np.log(np.log(n)) - 2 * log_lik

class ValidacaoCruzadaTemporal:
    """Validação cruzada para séries temporais."""
    
    def __init__(self, n_folds: int = 5, gap: int = 0):
        self.n_folds = n_folds
        self.gap = gap
    
    def gerar_indices(self, n: int):
        fold_size = n // (self.n_folds + 1)
        
        for i in range(self.n_folds):
            fim_treino = fold_size * (i + 1)
            inicio_teste = fim_treino + self.gap
            fim_teste = min(fim_treino + fold_size, n)
            
            yield (np.arange(fim_treino), np.arange(inicio_teste, fim_teste))
    
    def avaliar(self, funcao_treino: Callable, funcao_previsao: Callable,
                X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        mse_folds = []
        mae_folds = []
        
        for treino_idx, teste_idx in self.gerar_indices(len(y)):
            X_treino, X_teste = X[treino_idx], X[teste_idx]
            y_treino, y_teste = y[treino_idx], y[teste_idx]
            
            try:
                modelo = funcao_treino(X_treino, y_treino)
                y_pred = funcao_previsao(modelo, X_teste)
                
                mse_folds.append(np.mean((y_teste - y_pred) ** 2))
                mae_folds.append(np.mean(np.abs(y_teste - y_pred)))
            except:
                continue
        
        return {
            'mse_cv': np.mean(mse_folds) if mse_folds else np.inf,
            'mae_cv': np.mean(mae_folds) if mae_folds else np.inf,
            'std_mse': np.std(mse_folds) if mse_folds else np.inf
        }

class SeletorAutomatico:
    """Seleção automática do melhor modelo."""
    
    def __init__(self, criterio: str = 'aic', usar_cv: bool = True):
        self.criterio = criterio
        self.usar_cv = usar_cv
        self.modelos: List[ModeloCanditado] = []
        self.avaliacoes: Dict[str, ResultadoAvaliacao] = {}
    
    def adicionar_modelo(self, modelo: ModeloCanditado) -> None:
        self.modelos.append(modelo)
    
    def avaliar_todos(self, X: np.ndarray, y: np.ndarray) -> None:
        import time
        
        for modelo in self.modelos:
            print(f"Avaliando {modelo.nome}...")
            
            inicio = time.perf_counter()
            
            try:
                modelo_treinado = modelo.funcao_treino(X, y)
                tempo_treino = time.perf_counter() - inicio
                
                inicio = time.perf_counter()
                y_pred = modelo.funcao_previsao(modelo_treinado, X)
                tempo_previsao = time.perf_counter() - inicio
                
                mse = np.mean((y - y_pred) ** 2)
                mae = np.mean(np.abs(y - y_pred))
                ss_res = np.sum((y - y_pred) ** 2)
                ss_tot = np.sum((y - np.mean(y)) ** 2)
                r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
                
                n = len(y)
                k = len(modelo.hiperparametros) + 1
                log_lik = -0.5 * n * (np.log(2 * np.pi * mse) + 1)
                
                aic = CriterioInformacao.aic(n, k, log_lik)
                bic = CriterioInformacao.bic(n, k, log_lik)
                
                self.avaliacoes[modelo.nome] = ResultadoAvaliacao(
                    nome=modelo.nome,
                    metricas={'mse': mse, 'mae': mae, 'r2': r2, 'aic': aic, 'bic': bic},
                    tempo_treino=tempo_treino,
                    tempo_previsao=tempo_previsao
                )
            except Exception as e:
                print(f"  Erro: {e}")
    
    def selecionar(self) -> ResultadoSelecao:
        if not self.avaliacoes:
            raise ValueError("Nenhum modelo avaliado")
        
        ordenado = sorted(
            self.avaliacoes.items(),
            key=lambda x: x[1].metricas.get(self.criterio, np.inf)
        )
        
        rankings = {nome: i + 1 for i, (nome, _) in enumerate(ordenado)}
        melhor = ordenado[0][0]
        
        return ResultadoSelecao(
            melhor_modelo=melhor,
            rankings=rankings,
            avaliacoes=self.avaliacoes,
            criterio=self.criterio
        )
    
    def tabela_comparativa(self) -> pd.DataFrame:
        dados = []
        for nome, aval in self.avaliacoes.items():
            linha = {'Modelo': nome}
            linha.update(aval.metricas)
            linha['Tempo Treino'] = aval.tempo_treino
            dados.append(linha)
        
        df = pd.DataFrame(dados)
        return df.sort_values(self.criterio).reset_index(drop=True)

if __name__ == "__main__":
    np.random.seed(42)
    n = 200
    X = np.random.randn(n, 3)
    y = 2 * X[:, 0] - 1.5 * X[:, 1] + 0.5 * X[:, 2] + np.random.randn(n) * 0.5
    
    def treino_linear(X, y):
        coefs = np.linalg.lstsq(X, y, rcond=None)[0]
        return coefs
    
    def previsao_linear(modelo, X):
        return X @ modelo
    
    seletor = SeletorAutomatico(criterio='aic')
    seletor.adicionar_modelo(ModeloCanditado(
        'Linear', treino_linear, previsao_linear, {}
    ))
    
    seletor.avaliar_todos(X, y)
    resultado = seletor.selecionar()
    
    print(f"Melhor modelo: {resultado.melhor_modelo}")
    print(seletor.tabela_comparativa())
