#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo de Otimização de Hiperparâmetros
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026
"""

import numpy as np
from typing import Dict, List, Callable, Any, Optional, Tuple
from dataclasses import dataclass, field
from scipy.optimize import minimize, differential_evolution

@dataclass
class EspacoParametro:
    nome: str
    tipo: str  # 'int', 'float', 'choice'
    minimo: Optional[float] = None
    maximo: Optional[float] = None
    opcoes: Optional[List] = None
    log_scale: bool = False

@dataclass
class ResultadoOtimizacao:
    melhores_parametros: Dict
    melhor_valor: float
    historico: List[Dict]
    n_iteracoes: int
    convergiu: bool

class OtimizadorBayesiano:
    """Otimização Bayesiana simplificada."""
    
    def __init__(self, funcao_objetivo: Callable, espacos: List[EspacoParametro],
                 n_trials: int = 50, n_inicial: int = 10):
        self.funcao_objetivo = funcao_objetivo
        self.espacos = espacos
        self.n_trials = n_trials
        self.n_inicial = n_inicial
        self.historico: List[Dict] = []
        self.melhor_params: Dict = {}
        self.melhor_valor: float = np.inf
    
    def _amostrar(self, espaco: EspacoParametro) -> Any:
        if espaco.tipo == 'int':
            return int(np.random.randint(espaco.minimo, espaco.maximo + 1))
        elif espaco.tipo == 'float':
            if espaco.log_scale:
                return float(np.exp(np.random.uniform(np.log(espaco.minimo), np.log(espaco.maximo))))
            return float(np.random.uniform(espaco.minimo, espaco.maximo))
        elif espaco.tipo == 'choice':
            return np.random.choice(espaco.opcoes)
        return None
    
    def _amostrar_candidato(self) -> Dict:
        return {e.nome: self._amostrar(e) for e in self.espacos}
    
    def otimizar(self) -> ResultadoOtimizacao:
        for trial in range(self.n_trials):
            params = self._amostrar_candidato()
            
            try:
                valor = self.funcao_objetivo(params)
                
                self.historico.append({
                    'trial': trial,
                    'params': params.copy(),
                    'valor': valor
                })
                
                if valor < self.melhor_valor:
                    self.melhor_valor = valor
                    self.melhor_params = params.copy()
                    print(f"Trial {trial}: Novo melhor = {valor:.6f}")
            except Exception as e:
                continue
        
        return ResultadoOtimizacao(
            melhores_parametros=self.melhor_params,
            melhor_valor=self.melhor_valor,
            historico=self.historico,
            n_iteracoes=len(self.historico),
            convergiu=True
        )

class OtimizadorGridSearch:
    """Grid Search para hiperparâmetros."""
    
    def __init__(self, funcao_objetivo: Callable, grids: Dict[str, List]):
        self.funcao_objetivo = funcao_objetivo
        self.grids = grids
        self.melhor_params: Dict = {}
        self.melhor_valor: float = np.inf
    
    def otimizar(self) -> ResultadoOtimizacao:
        from itertools import product
        
        historico = []
        nomes = list(self.grids.keys())
        valores = list(self.grids.values())
        
        for combo in product(*valores):
            params = dict(zip(nomes, combo))
            
            try:
                valor = self.funcao_objetivo(params)
                historico.append({'params': params, 'valor': valor})
                
                if valor < self.melhor_valor:
                    self.melhor_valor = valor
                    self.melhor_params = params.copy()
            except:
                continue
        
        return ResultadoOtimizacao(
            melhores_parametros=self.melhor_params,
            melhor_valor=self.melhor_valor,
            historico=historico,
            n_iteracoes=len(historico),
            convergiu=True
        )

class OtimizadorEvolucionario:
    """Otimização por algoritmo evolutivo."""
    
    def __init__(self, funcao_objetivo: Callable, bounds: List[Tuple[float, float]],
                 nomes_params: List[str], max_iter: int = 100):
        self.funcao_objetivo = funcao_objetivo
        self.bounds = bounds
        self.nomes_params = nomes_params
        self.max_iter = max_iter
    
    def _wrapper(self, x: np.ndarray) -> float:
        params = dict(zip(self.nomes_params, x))
        return self.funcao_objetivo(params)
    
    def otimizar(self) -> ResultadoOtimizacao:
        result = differential_evolution(
            self._wrapper,
            self.bounds,
            maxiter=self.max_iter,
            seed=42,
            disp=False
        )
        
        params = dict(zip(self.nomes_params, result.x))
        
        return ResultadoOtimizacao(
            melhores_parametros=params,
            melhor_valor=result.fun,
            historico=[],
            n_iteracoes=result.nit,
            convergiu=result.success
        )

if __name__ == "__main__":
    def funcao_teste(params):
        x = params.get('x', 0)
        y = params.get('y', 0)
        return (x - 2)**2 + (y + 3)**2
    
    espacos = [
        EspacoParametro('x', 'float', -10, 10),
        EspacoParametro('y', 'float', -10, 10)
    ]
    
    otimizador = OtimizadorBayesiano(funcao_teste, espacos, n_trials=30)
    resultado = otimizador.otimizar()
    
    print(f"\nMelhores parâmetros: {resultado.melhores_parametros}")
    print(f"Melhor valor: {resultado.melhor_valor:.6f}")
