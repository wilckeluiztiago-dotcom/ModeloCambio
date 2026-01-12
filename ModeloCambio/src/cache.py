#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo 06: Sistema de Cache
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026
"""

import hashlib
import pickle
import json
import time
from pathlib import Path
from typing import Any, Optional, Dict, Callable, TypeVar, Generic
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import wraps
from collections import OrderedDict
import threading
import numpy as np
import gzip

T = TypeVar('T')

@dataclass
class ItemCache:
    """Item armazenado no cache."""
    valor: Any
    timestamp_criacao: float
    timestamp_acesso: float
    ttl_segundos: Optional[float]
    tamanho_bytes: int
    hits: int = 0
    
    @property
    def expirado(self) -> bool:
        if self.ttl_segundos is None:
            return False
        return time.time() - self.timestamp_criacao > self.ttl_segundos
    
    def atualizar_acesso(self) -> None:
        self.timestamp_acesso = time.time()
        self.hits += 1

@dataclass
class EstatisticasCache:
    """Estatísticas de uso do cache."""
    hits: int = 0
    misses: int = 0
    insercoes: int = 0
    evictions: int = 0
    bytes_totais: int = 0
    items_atuais: int = 0
    
    @property
    def taxa_acerto(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "taxa_acerto": f"{self.taxa_acerto:.2%}",
            "insercoes": self.insercoes,
            "evictions": self.evictions,
            "bytes_totais": self.bytes_totais,
            "items_atuais": self.items_atuais
        }

class CacheMemoria(Generic[T]):
    """Cache em memória com LRU eviction."""
    
    def __init__(self, capacidade: int = 1000, ttl_padrao: Optional[float] = None,
                 max_bytes: Optional[int] = None):
        self.capacidade = capacidade
        self.ttl_padrao = ttl_padrao
        self.max_bytes = max_bytes
        self._cache: OrderedDict[str, ItemCache] = OrderedDict()
        self._lock = threading.RLock()
        self._estatisticas = EstatisticasCache()
    
    def _gerar_chave(self, *args, **kwargs) -> str:
        """Gera chave hash única para os argumentos."""
        dados = pickle.dumps((args, sorted(kwargs.items())))
        return hashlib.sha256(dados).hexdigest()[:16]
    
    def _calcular_tamanho(self, valor: Any) -> int:
        """Estima tamanho em bytes do valor."""
        try:
            return len(pickle.dumps(valor))
        except:
            return 0
    
    def obter(self, chave: str) -> Optional[T]:
        """Obtém valor do cache."""
        with self._lock:
            if chave not in self._cache:
                self._estatisticas.misses += 1
                return None
            
            item = self._cache[chave]
            
            if item.expirado:
                self._remover_item(chave)
                self._estatisticas.misses += 1
                return None
            
            self._cache.move_to_end(chave)
            item.atualizar_acesso()
            self._estatisticas.hits += 1
            return item.valor
    
    def inserir(self, chave: str, valor: T, ttl: Optional[float] = None) -> None:
        """Insere valor no cache."""
        with self._lock:
            tamanho = self._calcular_tamanho(valor)
            ttl_efetivo = ttl if ttl is not None else self.ttl_padrao
            
            while len(self._cache) >= self.capacidade:
                self._evict_lru()
            
            if self.max_bytes:
                while self._estatisticas.bytes_totais + tamanho > self.max_bytes and self._cache:
                    self._evict_lru()
            
            agora = time.time()
            item = ItemCache(
                valor=valor,
                timestamp_criacao=agora,
                timestamp_acesso=agora,
                ttl_segundos=ttl_efetivo,
                tamanho_bytes=tamanho
            )
            
            if chave in self._cache:
                self._estatisticas.bytes_totais -= self._cache[chave].tamanho_bytes
                self._estatisticas.items_atuais -= 1
            
            self._cache[chave] = item
            self._cache.move_to_end(chave)
            self._estatisticas.insercoes += 1
            self._estatisticas.bytes_totais += tamanho
            self._estatisticas.items_atuais += 1
    
    def _remover_item(self, chave: str) -> None:
        """Remove item do cache."""
        if chave in self._cache:
            self._estatisticas.bytes_totais -= self._cache[chave].tamanho_bytes
            self._estatisticas.items_atuais -= 1
            del self._cache[chave]
    
    def _evict_lru(self) -> None:
        """Remove o item menos recentemente usado."""
        if self._cache:
            chave_lru = next(iter(self._cache))
            self._remover_item(chave_lru)
            self._estatisticas.evictions += 1
    
    def limpar(self) -> None:
        """Limpa todo o cache."""
        with self._lock:
            self._cache.clear()
            self._estatisticas.bytes_totais = 0
            self._estatisticas.items_atuais = 0
    
    def limpar_expirados(self) -> int:
        """Remove itens expirados."""
        with self._lock:
            chaves_expiradas = [k for k, v in self._cache.items() if v.expirado]
            for chave in chaves_expiradas:
                self._remover_item(chave)
            return len(chaves_expiradas)
    
    @property
    def estatisticas(self) -> EstatisticasCache:
        return self._estatisticas
    
    def __contains__(self, chave: str) -> bool:
        return chave in self._cache and not self._cache[chave].expirado
    
    def __len__(self) -> int:
        return len(self._cache)

class CacheDisco:
    """Cache persistente em disco."""
    
    def __init__(self, diretorio: Path, compressao: bool = True, ttl_padrao: Optional[float] = None):
        self.diretorio = Path(diretorio)
        self.diretorio.mkdir(parents=True, exist_ok=True)
        self.compressao = compressao
        self.ttl_padrao = ttl_padrao
        self._indice: Dict[str, Dict] = {}
        self._carregar_indice()
    
    def _caminho_arquivo(self, chave: str) -> Path:
        extensao = ".pkl.gz" if self.compressao else ".pkl"
        return self.diretorio / f"{chave}{extensao}"
    
    def _caminho_indice(self) -> Path:
        return self.diretorio / "_indice.json"
    
    def _carregar_indice(self) -> None:
        caminho = self._caminho_indice()
        if caminho.exists():
            try:
                with open(caminho, 'r') as f:
                    self._indice = json.load(f)
            except:
                self._indice = {}
    
    def _salvar_indice(self) -> None:
        with open(self._caminho_indice(), 'w') as f:
            json.dump(self._indice, f)
    
    def obter(self, chave: str) -> Optional[Any]:
        """Obtém valor do cache em disco."""
        if chave not in self._indice:
            return None
        
        info = self._indice[chave]
        if self.ttl_padrao and time.time() - info["criacao"] > self.ttl_padrao:
            self.remover(chave)
            return None
        
        caminho = self._caminho_arquivo(chave)
        if not caminho.exists():
            del self._indice[chave]
            return None
        
        try:
            if self.compressao:
                with gzip.open(caminho, 'rb') as f:
                    return pickle.load(f)
            else:
                with open(caminho, 'rb') as f:
                    return pickle.load(f)
        except:
            return None
    
    def inserir(self, chave: str, valor: Any) -> None:
        """Insere valor no cache em disco."""
        caminho = self._caminho_arquivo(chave)
        
        try:
            if self.compressao:
                with gzip.open(caminho, 'wb') as f:
                    pickle.dump(valor, f)
            else:
                with open(caminho, 'wb') as f:
                    pickle.dump(valor, f)
            
            self._indice[chave] = {
                "criacao": time.time(),
                "tamanho": caminho.stat().st_size
            }
            self._salvar_indice()
        except Exception as e:
            raise RuntimeError(f"Erro ao salvar cache: {e}")
    
    def remover(self, chave: str) -> None:
        """Remove item do cache."""
        if chave in self._indice:
            caminho = self._caminho_arquivo(chave)
            if caminho.exists():
                caminho.unlink()
            del self._indice[chave]
            self._salvar_indice()
    
    def limpar(self) -> None:
        """Limpa todo o cache."""
        for chave in list(self._indice.keys()):
            self.remover(chave)

class CacheHibrido:
    """Cache com camadas memória + disco."""
    
    def __init__(self, diretorio: Path, capacidade_memoria: int = 500,
                 ttl_memoria: float = 3600, ttl_disco: float = 86400):
        self.cache_memoria = CacheMemoria(capacidade=capacidade_memoria, ttl_padrao=ttl_memoria)
        self.cache_disco = CacheDisco(diretorio, ttl_padrao=ttl_disco)
    
    def obter(self, chave: str) -> Optional[Any]:
        """Busca primeiro na memória, depois no disco."""
        valor = self.cache_memoria.obter(chave)
        if valor is not None:
            return valor
        
        valor = self.cache_disco.obter(chave)
        if valor is not None:
            self.cache_memoria.inserir(chave, valor)
            return valor
        
        return None
    
    def inserir(self, chave: str, valor: Any, apenas_memoria: bool = False) -> None:
        """Insere em ambas as camadas."""
        self.cache_memoria.inserir(chave, valor)
        if not apenas_memoria:
            self.cache_disco.inserir(chave, valor)
    
    def limpar(self) -> None:
        """Limpa ambas as camadas."""
        self.cache_memoria.limpar()
        self.cache_disco.limpar()

def cache_funcao(cache: CacheMemoria, ttl: Optional[float] = None):
    """Decorador para cachear resultados de funções."""
    def decorador(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            chave = cache._gerar_chave(func.__name__, *args, **kwargs)
            resultado = cache.obter(chave)
            if resultado is not None:
                return resultado
            
            resultado = func(*args, **kwargs)
            cache.inserir(chave, resultado, ttl)
            return resultado
        
        wrapper.cache = cache
        wrapper.limpar_cache = cache.limpar
        return wrapper
    return decorador

cache_global = CacheMemoria(capacidade=1000, ttl_padrao=3600)

def obter_cache_global() -> CacheMemoria:
    return cache_global

if __name__ == "__main__":
    cache = CacheMemoria(capacidade=5, ttl_padrao=10)
    
    cache.inserir("chave1", np.random.randn(100))
    cache.inserir("chave2", {"dados": [1, 2, 3]})
    
    print("Valor recuperado:", cache.obter("chave1") is not None)
    print("Estatísticas:", cache.estatisticas.to_dict())
    
    @cache_funcao(cache)
    def funcao_cara(x):
        time.sleep(0.1)
        return x ** 2
    
    print("Primeira chamada:", funcao_cara(5))
    print("Segunda chamada (cache):", funcao_cara(5))
    print("Estatísticas finais:", cache.estatisticas.to_dict())
