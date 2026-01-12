#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo 24-26: Ensemble, Otimização e Seleção de Modelos
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Callable, Any
from dataclasses import dataclass, field
from scipy.optimize import minimize, differential_evolution
from sklearn.model_selection import TimeSeriesSplit
import warnings

# ============================================================================
# MÓDULO 24: ENSEMBLE
# ============================================================================

@dataclass
class ConfiguracaoEnsemble:
    metodo: str = 'media_ponderada'  # media_simples, media_ponderada, stacking
    otimizar_pesos: bool = True
    metrica_otimizacao: str = 'mse'

class EnsembleModelos:
    """Combina previsões de múltiplos modelos."""
    
    def __init__(self, config: ConfiguracaoEnsemble = None):
        self.config = config or ConfiguracaoEnsemble()
        self.modelos: Dict[str, Any] = {}
        self.pesos: Dict[str, float] = {}
        self._meta_modelo = None
    
    def adicionar_modelo(self, nome: str, modelo: Any, peso: float = 1.0) -> None:
        self.modelos[nome] = modelo
        self.pesos[nome] = peso
    
    def _normalizar_pesos(self) -> None:
        total = sum(self.pesos.values())
        if total > 0:
            self.pesos = {k: v/total for k, v in self.pesos.items()}
    
    def otimizar_pesos(self, previsoes: Dict[str, np.ndarray], 
                       y_real: np.ndarray) -> None:
        """Otimiza pesos minimizando erro."""
        nomes = list(previsoes.keys())
        
        def erro(pesos):
            pesos_norm = pesos / np.sum(pesos)
            combinada = sum(p * previsoes[n] for p, n in zip(pesos_norm, nomes))
            return np.mean((combinada - y_real) ** 2)
        
        x0 = np.ones(len(nomes)) / len(nomes)
        bounds = [(0.01, 0.99)] * len(nomes)
        result = minimize(erro, x0, bounds=bounds, method='L-BFGS-B')
        
        pesos_opt = result.x / np.sum(result.x)
        self.pesos = dict(zip(nomes, pesos_opt))
    
    def combinar(self, previsoes: Dict[str, np.ndarray]) -> np.ndarray:
        """Combina previsões dos modelos."""
        self._normalizar_pesos()
        
        if self.config.metodo == 'media_simples':
            return np.mean([previsoes[n] for n in self.modelos.keys()], axis=0)
        
        elif self.config.metodo == 'media_ponderada':
            return sum(self.pesos[n] * previsoes[n] for n in self.modelos.keys())
        
        elif self.config.metodo == 'stacking':
            if self._meta_modelo is None:
                return np.median([previsoes[n] for n in self.modelos.keys()], axis=0)
            X_meta = np.column_stack([previsoes[n] for n in self.modelos.keys()])
            return self._meta_modelo.predict(X_meta)
        
        return np.array([])
    
    def treinar_stacking(self, previsoes: Dict[str, np.ndarray], y_real: np.ndarray) -> None:
        """Treina meta-modelo para stacking."""
        X_meta = np.column_stack([previsoes[n] for n in self.modelos.keys()])
        coefs = np.linalg.lstsq(X_meta, y_real, rcond=None)[0]
        
        class MetaModelo:
            def __init__(self, coefs):
                self._coefs = coefs
            def predict(self, X):
                return X @ self._coefs
        
        self._meta_modelo = MetaModelo(coefs)

# ============================================================================
# MÓDULO 25: OTIMIZAÇÃO DE HIPERPARÂMETROS
# ============================================================================

@dataclass
class EspacoBusca:
    nome: str
    tipo: str  # 'int', 'float', 'choice'
    minimo: Optional[float] = None
    maximo: Optional[float] = None
    opcoes: Optional[List] = None
    log_scale: bool = False

class OtimizadorHiperparametros:
    """Otimização de hiperparâmetros."""
    
    def __init__(self, funcao_objetivo: Callable, espacos: List[EspacoBusca],
                 metodo: str = 'random', n_trials: int = 50):
        self.funcao_objetivo = funcao_objetivo
        self.espacos = espacos
        self.metodo = metodo
        self.n_trials = n_trials
        self.historico: List[Dict] = []
        self.melhor_params: Dict = {}
        self.melhor_valor: float = np.inf
    
    def _sample_param(self, espaco: EspacoBusca) -> Any:
        """Amostra um parâmetro do espaço de busca."""
        if espaco.tipo == 'int':
            return np.random.randint(espaco.minimo, espaco.maximo + 1)
        elif espaco.tipo == 'float':
            if espaco.log_scale:
                return np.exp(np.random.uniform(np.log(espaco.minimo), np.log(espaco.maximo)))
            return np.random.uniform(espaco.minimo, espaco.maximo)
        elif espaco.tipo == 'choice':
            return np.random.choice(espaco.opcoes)
        return None
    
    def otimizar_random(self) -> Dict:
        """Busca aleatória."""
        for _ in range(self.n_trials):
            params = {e.nome: self._sample_param(e) for e in self.espacos}
            
            try:
                valor = self.funcao_objetivo(params)
                self.historico.append({'params': params, 'valor': valor})
                
                if valor < self.melhor_valor:
                    self.melhor_valor = valor
                    self.melhor_params = params.copy()
            except:
                continue
        
        return self.melhor_params
    
    def otimizar_grid(self, pontos_por_dim: int = 5) -> Dict:
        """Busca em grade."""
        grids = []
        for e in self.espacos:
            if e.tipo == 'int':
                grids.append(np.linspace(e.minimo, e.maximo, pontos_por_dim).astype(int))
            elif e.tipo == 'float':
                if e.log_scale:
                    grids.append(np.logspace(np.log10(e.minimo), np.log10(e.maximo), pontos_por_dim))
                else:
                    grids.append(np.linspace(e.minimo, e.maximo, pontos_por_dim))
            elif e.tipo == 'choice':
                grids.append(e.opcoes)
        
        from itertools import product
        for combo in product(*grids):
            params = {e.nome: v for e, v in zip(self.espacos, combo)}
            try:
                valor = self.funcao_objetivo(params)
                if valor < self.melhor_valor:
                    self.melhor_valor = valor
                    self.melhor_params = params.copy()
            except:
                continue
        
        return self.melhor_params
    
    def otimizar(self) -> Dict:
        """Executa otimização."""
        if self.metodo == 'random':
            return self.otimizar_random()
        elif self.metodo == 'grid':
            return self.otimizar_grid()
        else:
            return self.otimizar_random()

# ============================================================================
# MÓDULO 26: SELEÇÃO DE MODELOS
# ============================================================================

@dataclass
class ResultadoSelecao:
    melhor_modelo: str
    rankings: Dict[str, int]
    metricas: Dict[str, Dict[str, float]]
    criterio: str

class SeletorModelos:
    """Seleção automática de modelos."""
    
    def __init__(self, criterio: str = 'aic', usar_cv: bool = True, n_folds: int = 5):
        self.criterio = criterio
        self.usar_cv = usar_cv
        self.n_folds = n_folds
        self.resultados: Dict[str, Dict] = {}
    
    def avaliar_modelo(self, nome: str, y_real: np.ndarray, 
                       y_previsto: np.ndarray, n_params: int) -> Dict[str, float]:
        """Avalia um modelo."""
        n = len(y_real)
        residuos = y_real - y_previsto
        ss_res = np.sum(residuos ** 2)
        
        # Métricas de erro
        mse = ss_res / n
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(residuos))
        mape = np.mean(np.abs(residuos / y_real)) * 100 if np.all(y_real != 0) else np.inf
        
        # Critérios de informação
        log_lik = -0.5 * n * (np.log(2 * np.pi * mse) + 1)
        aic = 2 * n_params - 2 * log_lik
        bic = n_params * np.log(n) - 2 * log_lik
        hqic = 2 * n_params * np.log(np.log(n)) - 2 * log_lik
        
        metricas = {
            'mse': mse, 'rmse': rmse, 'mae': mae, 'mape': mape,
            'aic': aic, 'bic': bic, 'hqic': hqic,
            'n_params': n_params, 'n_obs': n
        }
        
        self.resultados[nome] = metricas
        return metricas
    
    def cross_validate(self, modelo_func: Callable, X: np.ndarray, 
                       y: np.ndarray) -> Dict[str, float]:
        """Validação cruzada temporal."""
        tscv = TimeSeriesSplit(n_splits=self.n_folds)
        scores = {'mse': [], 'mae': []}
        
        for train_idx, test_idx in tscv.split(X):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            try:
                y_pred = modelo_func(X_train, y_train, X_test)
                scores['mse'].append(np.mean((y_test - y_pred) ** 2))
                scores['mae'].append(np.mean(np.abs(y_test - y_pred)))
            except:
                continue
        
        return {k: np.mean(v) for k, v in scores.items()}
    
    def selecionar(self) -> ResultadoSelecao:
        """Seleciona melhor modelo."""
        if not self.resultados:
            raise ValueError("Nenhum modelo avaliado")
        
        # Ordenar por critério
        ordenado = sorted(self.resultados.items(), 
                         key=lambda x: x[1].get(self.criterio, np.inf))
        
        rankings = {nome: i+1 for i, (nome, _) in enumerate(ordenado)}
        melhor = ordenado[0][0]
        
        return ResultadoSelecao(
            melhor_modelo=melhor,
            rankings=rankings,
            metricas=self.resultados,
            criterio=self.criterio
        )
    
    def comparar_modelos(self) -> pd.DataFrame:
        """Retorna tabela comparativa."""
        if not self.resultados:
            return pd.DataFrame()
        
        df = pd.DataFrame(self.resultados).T
        df = df.round(4)
        df = df.sort_values(self.criterio)
        return df

class TesteDieboldMariano:
    """Teste Diebold-Mariano para comparação de previsões."""
    
    @staticmethod
    def testar(e1: np.ndarray, e2: np.ndarray, h: int = 1) -> Dict:
        """
        Testa H0: modelos têm mesma acurácia.
        
        Parâmetros:
        -----------
        e1, e2 : np.ndarray
            Erros de previsão dos dois modelos
        h : int
            Horizonte de previsão
        """
        d = e1**2 - e2**2
        n = len(d)
        
        d_mean = np.mean(d)
        
        # Autocovariância
        gamma = np.zeros(h)
        for k in range(h):
            gamma[k] = np.cov(d[k:], d[:n-k])[0, 1] if k > 0 else np.var(d)
        
        # Variância de longo prazo
        var_d = gamma[0] + 2 * np.sum(gamma[1:])
        var_d = max(var_d, 1e-10)
        
        # Estatística DM
        dm_stat = d_mean / np.sqrt(var_d / n)
        p_valor = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
        
        from scipy import stats
        return {
            'estatistica': dm_stat,
            'p_valor': p_valor,
            'media_diferenca': d_mean,
            'modelo1_melhor': d_mean < 0
        }

if __name__ == "__main__":
    np.random.seed(42)
    n = 200
    y_real = np.random.randn(n).cumsum()
    y_prev1 = y_real + np.random.randn(n) * 0.5
    y_prev2 = y_real + np.random.randn(n) * 0.8
    y_prev3 = y_real + np.random.randn(n) * 0.3
    
    # Ensemble
    ensemble = EnsembleModelos()
    previsoes = {'modelo1': y_prev1, 'modelo2': y_prev2, 'modelo3': y_prev3}
    ensemble.otimizar_pesos(previsoes, y_real)
    print(f"Pesos otimizados: {ensemble.pesos}")
    
    combinada = ensemble.combinar(previsoes)
    print(f"MSE combinada: {np.mean((combinada - y_real)**2):.4f}")
    
    # Seleção
    seletor = SeletorModelos(criterio='aic')
    seletor.avaliar_modelo('modelo1', y_real, y_prev1, 5)
    seletor.avaliar_modelo('modelo2', y_real, y_prev2, 3)
    seletor.avaliar_modelo('modelo3', y_real, y_prev3, 4)
    
    resultado = seletor.selecionar()
    print(f"\nMelhor modelo: {resultado.melhor_modelo}")
    print(f"Rankings: {resultado.rankings}")
