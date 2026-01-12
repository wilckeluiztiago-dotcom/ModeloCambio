#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo 07: Sistema de Processamento Paralelo
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026
"""

import os
import multiprocessing as mp
from multiprocessing import Pool, Queue, Process, Manager
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed, Future
from typing import (
    Any, Callable, Dict, List, Optional, Tuple, TypeVar, Generic,
    Iterator, Sequence, Union
)
from dataclasses import dataclass, field
from datetime import datetime
import threading
import time
import queue
from functools import partial, wraps
from contextlib import contextmanager
import numpy as np
import traceback

T = TypeVar('T')
R = TypeVar('R')

@dataclass
class ResultadoTarefa(Generic[T]):
    """Resultado de uma tarefa executada."""
    id_tarefa: str
    valor: Optional[T]
    sucesso: bool
    erro: Optional[str]
    tempo_execucao: float
    worker_id: Optional[int]
    
    @classmethod
    def sucesso_resultado(cls, id_tarefa: str, valor: T, tempo: float, worker_id: int = None) -> 'ResultadoTarefa[T]':
        return cls(id_tarefa, valor, True, None, tempo, worker_id)
    
    @classmethod
    def falha_resultado(cls, id_tarefa: str, erro: str, tempo: float, worker_id: int = None) -> 'ResultadoTarefa[T]':
        return cls(id_tarefa, None, False, erro, tempo, worker_id)

@dataclass
class EstatisticasExecucao:
    """Estatísticas de execução paralela."""
    total_tarefas: int = 0
    tarefas_concluidas: int = 0
    tarefas_falhas: int = 0
    tempo_total: float = 0.0
    tempo_medio: float = 0.0
    tempo_maximo: float = 0.0
    tempo_minimo: float = float('inf')
    
    def atualizar(self, tempo: float, sucesso: bool) -> None:
        self.total_tarefas += 1
        self.tempo_total += tempo
        self.tempo_maximo = max(self.tempo_maximo, tempo)
        self.tempo_minimo = min(self.tempo_minimo, tempo)
        self.tempo_medio = self.tempo_total / self.total_tarefas
        if sucesso:
            self.tarefas_concluidas += 1
        else:
            self.tarefas_falhas += 1

class PoolWorkers:
    """Pool de workers para processamento paralelo."""
    
    def __init__(self, num_workers: Optional[int] = None, usar_processos: bool = False):
        self.num_workers = num_workers or os.cpu_count()
        self.usar_processos = usar_processos
        self._executor: Optional[Union[ThreadPoolExecutor, ProcessPoolExecutor]] = None
        self._estatisticas = EstatisticasExecucao()
        self._lock = threading.Lock()
    
    def __enter__(self) -> 'PoolWorkers':
        self.iniciar()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.encerrar()
    
    def iniciar(self) -> None:
        """Inicia o pool de workers."""
        if self.usar_processos:
            self._executor = ProcessPoolExecutor(max_workers=self.num_workers)
        else:
            self._executor = ThreadPoolExecutor(max_workers=self.num_workers)
    
    def encerrar(self, aguardar: bool = True) -> None:
        """Encerra o pool de workers."""
        if self._executor:
            self._executor.shutdown(wait=aguardar)
            self._executor = None
    
    def submeter(self, funcao: Callable[..., T], *args, **kwargs) -> Future:
        """Submete uma tarefa para execução."""
        if not self._executor:
            raise RuntimeError("Pool não iniciado")
        return self._executor.submit(funcao, *args, **kwargs)
    
    def mapear(self, funcao: Callable[[T], R], itens: Sequence[T], 
               chunk_size: int = 1) -> List[R]:
        """Aplica função a todos os itens em paralelo."""
        if not self._executor:
            self.iniciar()
        
        resultados = []
        with self._executor as executor:
            futuros = {executor.submit(funcao, item): i for i, item in enumerate(itens)}
            resultados = [None] * len(itens)
            
            for futuro in as_completed(futuros):
                indice = futuros[futuro]
                inicio = time.perf_counter()
                try:
                    resultados[indice] = futuro.result()
                    tempo = time.perf_counter() - inicio
                    with self._lock:
                        self._estatisticas.atualizar(tempo, True)
                except Exception as e:
                    tempo = time.perf_counter() - inicio
                    with self._lock:
                        self._estatisticas.atualizar(tempo, False)
                    raise
        
        return resultados
    
    def mapear_async(self, funcao: Callable[[T], R], itens: Sequence[T]) -> Iterator[ResultadoTarefa[R]]:
        """Mapeamento assíncrono com resultados sob demanda."""
        if not self._executor:
            self.iniciar()
        
        futuros = {}
        for i, item in enumerate(itens):
            futuro = self._executor.submit(funcao, item)
            futuros[futuro] = str(i)
        
        for futuro in as_completed(futuros):
            id_tarefa = futuros[futuro]
            inicio = time.perf_counter()
            try:
                valor = futuro.result()
                tempo = time.perf_counter() - inicio
                yield ResultadoTarefa.sucesso_resultado(id_tarefa, valor, tempo)
            except Exception as e:
                tempo = time.perf_counter() - inicio
                yield ResultadoTarefa.falha_resultado(id_tarefa, str(e), tempo)
    
    @property
    def estatisticas(self) -> EstatisticasExecucao:
        return self._estatisticas

def executar_paralelo_processos(funcao: Callable[[T], R], itens: List[T],
                                 num_workers: Optional[int] = None) -> List[R]:
    """Executa função em paralelo usando processos."""
    num_workers = num_workers or os.cpu_count()
    with Pool(processes=num_workers) as pool:
        return pool.map(funcao, itens)

def executar_paralelo_threads(funcao: Callable[[T], R], itens: List[T],
                               num_workers: Optional[int] = None) -> List[R]:
    """Executa função em paralelo usando threads."""
    num_workers = num_workers or os.cpu_count()
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        return list(executor.map(funcao, itens))

class FilaTarefas:
    """Fila de tarefas thread-safe."""
    
    def __init__(self, maxsize: int = 0):
        self._fila = queue.Queue(maxsize=maxsize)
        self._resultados: Dict[str, Any] = {}
        self._lock = threading.Lock()
    
    def adicionar(self, id_tarefa: str, funcao: Callable, *args, **kwargs) -> None:
        """Adiciona tarefa à fila."""
        self._fila.put((id_tarefa, funcao, args, kwargs))
    
    def obter(self, timeout: Optional[float] = None) -> Optional[Tuple]:
        """Obtém próxima tarefa da fila."""
        try:
            return self._fila.get(timeout=timeout)
        except queue.Empty:
            return None
    
    def registrar_resultado(self, id_tarefa: str, resultado: Any) -> None:
        """Registra resultado de tarefa."""
        with self._lock:
            self._resultados[id_tarefa] = resultado
    
    def obter_resultado(self, id_tarefa: str) -> Optional[Any]:
        """Obtém resultado de tarefa."""
        return self._resultados.get(id_tarefa)
    
    @property
    def tamanho(self) -> int:
        return self._fila.qsize()
    
    @property
    def vazia(self) -> bool:
        return self._fila.empty()

class ProcessadorBatch:
    """Processa dados em batches paralelos."""
    
    def __init__(self, tamanho_batch: int = 1000, num_workers: Optional[int] = None):
        self.tamanho_batch = tamanho_batch
        self.num_workers = num_workers or os.cpu_count()
    
    def processar(self, dados: np.ndarray, funcao: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        """Processa array em batches paralelos."""
        num_batches = (len(dados) + self.tamanho_batch - 1) // self.tamanho_batch
        batches = np.array_split(dados, num_batches)
        
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            resultados = list(executor.map(funcao, batches))
        
        return np.concatenate(resultados)
    
    def processar_dataframe(self, df, funcao: Callable, colunas: List[str] = None) -> Any:
        """Processa DataFrame em paralelo."""
        import pandas as pd
        
        if colunas is None:
            colunas = df.columns.tolist()
        
        def processar_coluna(col):
            return funcao(df[col])
        
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            resultados = dict(zip(colunas, executor.map(processar_coluna, colunas)))
        
        return pd.DataFrame(resultados, index=df.index)

@contextmanager
def pool_temporario(num_workers: Optional[int] = None, usar_processos: bool = False):
    """Context manager para pool temporário."""
    pool = PoolWorkers(num_workers, usar_processos)
    pool.iniciar()
    try:
        yield pool
    finally:
        pool.encerrar()

def paralelo(num_workers: Optional[int] = None, usar_processos: bool = False):
    """Decorador para paralelizar listas de argumentos."""
    def decorador(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(itens: List[Any]) -> List[Any]:
            if usar_processos:
                return executar_paralelo_processos(func, itens, num_workers)
            else:
                return executar_paralelo_threads(func, itens, num_workers)
        return wrapper
    return decorador

def chunked_parallel(dados: List[T], funcao: Callable[[List[T]], R],
                     chunk_size: int = 100, num_workers: Optional[int] = None) -> List[R]:
    """Processa dados em chunks paralelos."""
    chunks = [dados[i:i+chunk_size] for i in range(0, len(dados), chunk_size)]
    return executar_paralelo_threads(funcao, chunks, num_workers)

class MonitorProgresso:
    """Monitor de progresso para tarefas paralelas."""
    
    def __init__(self, total: int, atualizar_a_cada: int = 1):
        self.total = total
        self.atualizar_a_cada = atualizar_a_cada
        self._contador = 0
        self._lock = threading.Lock()
        self._inicio = time.perf_counter()
    
    def incrementar(self) -> None:
        with self._lock:
            self._contador += 1
            if self._contador % self.atualizar_a_cada == 0:
                self._exibir_progresso()
    
    def _exibir_progresso(self) -> None:
        elapsed = time.perf_counter() - self._inicio
        pct = self._contador / self.total * 100
        eta = (elapsed / self._contador) * (self.total - self._contador) if self._contador > 0 else 0
        print(f"\rProgresso: {self._contador}/{self.total} ({pct:.1f}%) - ETA: {eta:.1f}s", end="")
    
    @property
    def concluido(self) -> bool:
        return self._contador >= self.total

if __name__ == "__main__":
    def funcao_teste(x):
        time.sleep(0.1)
        return x ** 2
    
    dados = list(range(20))
    
    print("Executando com threads...")
    with pool_temporario(num_workers=4) as pool:
        resultados = pool.mapear(funcao_teste, dados)
    print(f"Resultados: {resultados[:5]}...")
    print(f"Estatísticas: total={pool.estatisticas.total_tarefas}, tempo_medio={pool.estatisticas.tempo_medio:.4f}s")
    
    print("\nProcessando batches...")
    processador = ProcessadorBatch(tamanho_batch=100)
    array = np.random.randn(1000)
    resultado = processador.processar(array, lambda x: x ** 2)
    print(f"Shape resultado: {resultado.shape}")
