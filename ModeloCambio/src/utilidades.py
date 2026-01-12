#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo 08: Funções Utilitárias
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026
"""

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from typing import Any, Callable, Dict, List, Optional, Tuple, Union, TypeVar
from datetime import datetime, timedelta, date
from functools import wraps, reduce
import time
import hashlib
import json
import re
from pathlib import Path
from scipy import stats
from scipy.special import gamma as gamma_func
import warnings

T = TypeVar('T')

# =============================================================================
# FUNÇÕES MATEMÁTICAS E ESTATÍSTICAS
# =============================================================================

def media_movel(serie: np.ndarray, janela: int, tipo: str = "simples") -> np.ndarray:
    """Calcula média móvel simples ou exponencial."""
    if tipo == "simples":
        pesos = np.ones(janela) / janela
        return np.convolve(serie, pesos, mode='valid')
    elif tipo == "exponencial":
        alpha = 2 / (janela + 1)
        resultado = np.zeros(len(serie))
        resultado[0] = serie[0]
        for i in range(1, len(serie)):
            resultado[i] = alpha * serie[i] + (1 - alpha) * resultado[i-1]
        return resultado
    elif tipo == "ponderada":
        pesos = np.arange(1, janela + 1)
        pesos = pesos / pesos.sum()
        return np.convolve(serie, pesos[::-1], mode='valid')
    else:
        raise ValueError(f"Tipo de média móvel desconhecido: {tipo}")

def volatilidade_realizada(retornos: np.ndarray, janela: int = 21, anualizar: bool = True) -> np.ndarray:
    """Calcula volatilidade realizada com janela móvel."""
    vol = pd.Series(retornos).rolling(window=janela).std().values
    if anualizar:
        vol *= np.sqrt(252)
    return vol

def retorno_logaritmico(precos: np.ndarray) -> np.ndarray:
    """Calcula retornos logarítmicos."""
    return np.diff(np.log(precos))

def retorno_simples(precos: np.ndarray) -> np.ndarray:
    """Calcula retornos simples."""
    return np.diff(precos) / precos[:-1]

def autocorrelacao(serie: np.ndarray, max_lags: int = 40) -> np.ndarray:
    """Calcula função de autocorrelação."""
    n = len(serie)
    media = np.mean(serie)
    var = np.var(serie)
    acf = np.zeros(max_lags + 1)
    
    for k in range(max_lags + 1):
        if k == 0:
            acf[k] = 1.0
        else:
            cov = np.sum((serie[k:] - media) * (serie[:-k] - media)) / n
            acf[k] = cov / var
    
    return acf

def autocorrelacao_parcial(serie: np.ndarray, max_lags: int = 40) -> np.ndarray:
    """Calcula função de autocorrelação parcial (Durbin-Levinson)."""
    acf = autocorrelacao(serie, max_lags)
    pacf = np.zeros(max_lags + 1)
    pacf[0] = 1.0
    pacf[1] = acf[1]
    
    phi = np.zeros((max_lags + 1, max_lags + 1))
    phi[1, 1] = acf[1]
    
    for k in range(2, max_lags + 1):
        num = acf[k] - sum(phi[k-1, j] * acf[k-j] for j in range(1, k))
        den = 1 - sum(phi[k-1, j] * acf[j] for j in range(1, k))
        phi[k, k] = num / den if abs(den) > 1e-10 else 0
        
        for j in range(1, k):
            phi[k, j] = phi[k-1, j] - phi[k, k] * phi[k-1, k-j]
        
        pacf[k] = phi[k, k]
    
    return pacf

def estatisticas_descritivas(serie: np.ndarray) -> Dict[str, float]:
    """Calcula estatísticas descritivas completas."""
    serie_limpa = serie[~np.isnan(serie)]
    n = len(serie_limpa)
    
    return {
        "contagem": n,
        "media": float(np.mean(serie_limpa)),
        "mediana": float(np.median(serie_limpa)),
        "desvio_padrao": float(np.std(serie_limpa, ddof=1)),
        "variancia": float(np.var(serie_limpa, ddof=1)),
        "minimo": float(np.min(serie_limpa)),
        "maximo": float(np.max(serie_limpa)),
        "amplitude": float(np.max(serie_limpa) - np.min(serie_limpa)),
        "assimetria": float(stats.skew(serie_limpa)),
        "curtose": float(stats.kurtosis(serie_limpa)),
        "percentil_25": float(np.percentile(serie_limpa, 25)),
        "percentil_75": float(np.percentile(serie_limpa, 75)),
        "iqr": float(np.percentile(serie_limpa, 75) - np.percentile(serie_limpa, 25)),
    }

def normalizar_zscore(dados: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Normalização Z-score. Retorna dados normalizados, média e desvio padrão."""
    media = np.nanmean(dados)
    std = np.nanstd(dados)
    normalizado = (dados - media) / std
    return normalizado, media, std

def desnormalizar_zscore(dados: np.ndarray, media: float, std: float) -> np.ndarray:
    """Reverte normalização Z-score."""
    return dados * std + media

def normalizar_minmax(dados: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Normalização Min-Max para [0, 1]."""
    minimo = np.nanmin(dados)
    maximo = np.nanmax(dados)
    normalizado = (dados - minimo) / (maximo - minimo)
    return normalizado, minimo, maximo

def desnormalizar_minmax(dados: np.ndarray, minimo: float, maximo: float) -> np.ndarray:
    """Reverte normalização Min-Max."""
    return dados * (maximo - minimo) + minimo

# =============================================================================
# FUNÇÕES DE MANIPULAÇÃO DE DATAS
# =============================================================================

def gerar_datas_uteis(inicio: datetime, fim: datetime, feriados: List[datetime] = None) -> List[datetime]:
    """Gera lista de dias úteis entre duas datas."""
    feriados = set(feriados) if feriados else set()
    datas = []
    atual = inicio
    while atual <= fim:
        if atual.weekday() < 5 and atual not in feriados:
            datas.append(atual)
        atual += timedelta(days=1)
    return datas

def proximo_dia_util(data: datetime, feriados: List[datetime] = None) -> datetime:
    """Retorna próximo dia útil."""
    feriados = set(feriados) if feriados else set()
    proxima = data + timedelta(days=1)
    while proxima.weekday() >= 5 or proxima in feriados:
        proxima += timedelta(days=1)
    return proxima

def dias_uteis_entre(inicio: datetime, fim: datetime, feriados: List[datetime] = None) -> int:
    """Conta dias úteis entre duas datas."""
    return len(gerar_datas_uteis(inicio, fim, feriados))

def string_para_data(texto: str, formato: str = "%Y-%m-%d") -> datetime:
    """Converte string para datetime."""
    return datetime.strptime(texto, formato)

def data_para_string(data: datetime, formato: str = "%Y-%m-%d") -> str:
    """Converte datetime para string."""
    return data.strftime(formato)

# =============================================================================
# FUNÇÕES DE ARRAY E DATAFRAME
# =============================================================================

def criar_lags(serie: np.ndarray, lags: int) -> np.ndarray:
    """Cria matriz com colunas de lags."""
    n = len(serie)
    resultado = np.full((n, lags), np.nan)
    for i in range(lags):
        resultado[i+1:, i] = serie[:n-i-1]
    return resultado

def criar_janela_temporal(serie: np.ndarray, tamanho_janela: int) -> np.ndarray:
    """Cria matriz de janelas temporais para redes neurais."""
    n = len(serie) - tamanho_janela + 1
    resultado = np.zeros((n, tamanho_janela))
    for i in range(n):
        resultado[i] = serie[i:i+tamanho_janela]
    return resultado

def alinhar_series(series: List[np.ndarray], datas: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Alinha múltiplas séries temporais por data."""
    todas_datas = sorted(set.union(*[set(d) for d in datas]))
    resultado = np.full((len(todas_datas), len(series)), np.nan)
    
    for j, (serie, data) in enumerate(zip(series, datas)):
        mapa = {d: i for i, d in enumerate(data)}
        for i, d in enumerate(todas_datas):
            if d in mapa:
                resultado[i, j] = serie[mapa[d]]
    
    return resultado, np.array(todas_datas)

def interpolar_missing(serie: np.ndarray, metodo: str = "linear") -> np.ndarray:
    """Interpola valores faltantes."""
    s = pd.Series(serie)
    return s.interpolate(method=metodo).values

def remover_outliers(serie: np.ndarray, metodo: str = "iqr", limiar: float = 1.5) -> np.ndarray:
    """Remove ou marca outliers."""
    if metodo == "iqr":
        q1 = np.percentile(serie, 25)
        q3 = np.percentile(serie, 75)
        iqr = q3 - q1
        limite_inferior = q1 - limiar * iqr
        limite_superior = q3 + limiar * iqr
    elif metodo == "zscore":
        media = np.mean(serie)
        std = np.std(serie)
        limite_inferior = media - limiar * std
        limite_superior = media + limiar * std
    else:
        raise ValueError(f"Método desconhecido: {metodo}")
    
    resultado = serie.copy()
    outliers = (serie < limite_inferior) | (serie > limite_superior)
    resultado[outliers] = np.nan
    return resultado

# =============================================================================
# FUNÇÕES DE TESTE ESTATÍSTICO
# =============================================================================

def teste_ljung_box(residuos: np.ndarray, lags: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    """Teste de Ljung-Box para autocorrelação."""
    n = len(residuos)
    acf = autocorrelacao(residuos, lags)[1:]
    estatisticas = np.zeros(lags)
    p_valores = np.zeros(lags)
    
    for h in range(1, lags + 1):
        soma = sum((acf[k-1]**2) / (n - k) for k in range(1, h + 1))
        estatisticas[h-1] = n * (n + 2) * soma
        p_valores[h-1] = 1 - stats.chi2.cdf(estatisticas[h-1], h)
    
    return estatisticas, p_valores

def teste_jarque_bera(dados: np.ndarray) -> Tuple[float, float]:
    """Teste de Jarque-Bera para normalidade."""
    n = len(dados)
    s = stats.skew(dados)
    k = stats.kurtosis(dados)
    jb = (n / 6) * (s**2 + (k**2 / 4))
    p_valor = 1 - stats.chi2.cdf(jb, 2)
    return jb, p_valor

def teste_durbin_watson(residuos: np.ndarray) -> float:
    """Estatística de Durbin-Watson."""
    diff = np.diff(residuos)
    return np.sum(diff**2) / np.sum(residuos**2)

# =============================================================================
# FUNÇÕES UTILITÁRIAS GERAIS
# =============================================================================

def medir_tempo(func: Callable) -> Callable:
    """Decorador para medir tempo de execução."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        inicio = time.perf_counter()
        resultado = func(*args, **kwargs)
        tempo = time.perf_counter() - inicio
        print(f"{func.__name__} executado em {tempo:.4f}s")
        return resultado
    return wrapper

def gerar_hash(objeto: Any) -> str:
    """Gera hash SHA-256 de um objeto."""
    dados = json.dumps(objeto, sort_keys=True, default=str)
    return hashlib.sha256(dados.encode()).hexdigest()

def formatar_numero_grande(numero: float, casas: int = 2) -> str:
    """Formata números grandes (K, M, B)."""
    sufixos = ['', 'K', 'M', 'B', 'T']
    for i, sufixo in enumerate(sufixos):
        if abs(numero) < 1000:
            return f"{numero:.{casas}f}{sufixo}"
        numero /= 1000
    return f"{numero:.{casas}f}Q"

def formatar_moeda(valor: float, simbolo: str = "R$", casas: int = 2) -> str:
    """Formata valor como moeda."""
    return f"{simbolo} {valor:,.{casas}f}".replace(",", "_").replace(".", ",").replace("_", ".")

def combinar_dicionarios(*dicts: Dict) -> Dict:
    """Combina múltiplos dicionários."""
    return reduce(lambda x, y: {**x, **y}, dicts, {})

def garantir_diretorio(caminho: Union[str, Path]) -> Path:
    """Garante que diretório existe."""
    path = Path(caminho)
    path.mkdir(parents=True, exist_ok=True)
    return path

def truncar_string(texto: str, max_chars: int, sufixo: str = "...") -> str:
    """Trunca string se exceder tamanho máximo."""
    if len(texto) <= max_chars:
        return texto
    return texto[:max_chars - len(sufixo)] + sufixo

if __name__ == "__main__":
    np.random.seed(42)
    serie = np.random.randn(100).cumsum() + 100
    
    print("Estatísticas:", estatisticas_descritivas(serie))
    
    retornos = retorno_logaritmico(serie)
    print(f"Retornos shape: {retornos.shape}")
    
    mm = media_movel(serie, 10)
    print(f"Média móvel shape: {mm.shape}")
    
    acf = autocorrelacao(retornos, 10)
    print(f"ACF: {acf}")
    
    jb, p_valor = teste_jarque_bera(retornos)
    print(f"Jarque-Bera: {jb:.4f}, p-valor: {p_valor:.4f}")
