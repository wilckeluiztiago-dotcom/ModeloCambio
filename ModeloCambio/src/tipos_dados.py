#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo 02: Tipos de Dados Customizados
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Union, NamedTuple, Generic, TypeVar
from datetime import datetime
from abc import ABC, abstractmethod
import numpy as np
from numpy.typing import NDArray

T = TypeVar('T')
Vetor = NDArray[np.float64]
Matriz = NDArray[np.float64]

class ResultadoADF(NamedTuple):
    estatistica: float
    p_valor: float
    lags_usados: int
    num_observacoes: int
    valores_criticos: Dict[str, float]
    estatistica_icbest: Optional[float]
    rejeita_h0: bool
    conclusao: str

class ResultadoKPSS(NamedTuple):
    estatistica: float
    p_valor: float
    lags_usados: int
    valores_criticos: Dict[str, float]
    rejeita_h0: bool
    conclusao: str

class ResultadoPhillipsPerron(NamedTuple):
    estatistica: float
    p_valor: float
    lags_truncamento: int
    valores_criticos: Dict[str, float]
    rejeita_h0: bool
    conclusao: str

class ResultadoJohansen(NamedTuple):
    estatistica_trace: np.ndarray
    valores_criticos_trace: np.ndarray
    estatistica_max_eig: np.ndarray
    valores_criticos_max_eig: np.ndarray
    rank_cointegracao: int
    autovetores: np.ndarray
    autovalores: np.ndarray
    vetores_cointegracao: np.ndarray
    conclusao: str

class ResultadoEngleGranger(NamedTuple):
    estatistica: float
    p_valor: float
    valores_criticos: Dict[str, float]
    residuos_cointegracao: np.ndarray
    coeficientes_longo_prazo: np.ndarray
    cointegracao_presente: bool
    conclusao: str

class ResultadoCausalidadeGranger(NamedTuple):
    estatistica_f: float
    p_valor: float
    graus_liberdade: Tuple[int, int]
    lags_testados: int
    rejeita_h0: bool
    variavel_causa: str
    variavel_efeito: str
    conclusao: str

class OrdemARIMA(NamedTuple):
    p: int
    d: int
    q: int

class OrdemSARIMA(NamedTuple):
    p: int
    d: int
    q: int
    P: int
    D: int
    Q: int
    s: int

class OrdemGARCH(NamedTuple):
    p: int
    q: int

class ParametrosARIMA(NamedTuple):
    ar_coefs: np.ndarray
    ma_coefs: np.ndarray
    constante: float
    variancia_residuos: float
    aic: float
    bic: float
    hqic: float
    log_verossimilhanca: float

class ParametrosVECM(NamedTuple):
    alpha: np.ndarray
    beta: np.ndarray
    gamma: List[np.ndarray]
    constante: np.ndarray
    tendencia: Optional[np.ndarray]
    rank: int
    aic: float
    bic: float

class ParametrosGARCH(NamedTuple):
    omega: float
    alpha: np.ndarray
    beta: np.ndarray
    gamma: Optional[np.ndarray]
    graus_liberdade: Optional[float]
    assimetria: Optional[float]
    persistencia: float
    variancia_incondicional: float
    aic: float
    bic: float

@dataclass
class SerieTemporal:
    nome: str
    valores: np.ndarray
    datas: np.ndarray
    frequencia: str
    unidade: str
    fonte: str
    descricao: str = ""
    moeda: Optional[str] = None
    transformada: bool = False
    transformacao_aplicada: Optional[str] = None
    
    def __post_init__(self):
        if len(self.valores) != len(self.datas):
            raise ValueError("Valores e datas devem ter o mesmo tamanho")
    
    @property
    def tamanho(self) -> int:
        return len(self.valores)
    
    @property
    def data_inicio(self) -> datetime:
        return self.datas[0]
    
    @property
    def data_fim(self) -> datetime:
        return self.datas[-1]
    
    @property
    def media(self) -> float:
        return float(np.nanmean(self.valores))
    
    @property
    def desvio_padrao(self) -> float:
        return float(np.nanstd(self.valores))
    
    @property
    def minimo(self) -> float:
        return float(np.nanmin(self.valores))
    
    @property
    def maximo(self) -> float:
        return float(np.nanmax(self.valores))
    
    @property
    def tem_valores_faltantes(self) -> bool:
        return bool(np.any(np.isnan(self.valores)))
    
    def retorno_log(self) -> 'SerieTemporal':
        retornos = np.diff(np.log(self.valores))
        return SerieTemporal(
            nome=f"{self.nome}_retorno_log",
            valores=retornos,
            datas=self.datas[1:],
            frequencia=self.frequencia,
            unidade="retorno",
            fonte=self.fonte,
            transformada=True,
            transformacao_aplicada="retorno_log"
        )
    
    def diferenca(self, ordem: int = 1) -> 'SerieTemporal':
        valores_diff = np.diff(self.valores, n=ordem)
        return SerieTemporal(
            nome=f"{self.nome}_diff{ordem}",
            valores=valores_diff,
            datas=self.datas[ordem:],
            frequencia=self.frequencia,
            unidade=self.unidade,
            fonte=self.fonte,
            transformada=True,
            transformacao_aplicada=f"diff_{ordem}"
        )

@dataclass
class ConjuntoDados:
    nome: str
    series: Dict[str, SerieTemporal]
    data_inicio: datetime
    data_fim: datetime
    frequencia: str
    indice_temporal: np.ndarray
    
    @property
    def nomes_variaveis(self) -> List[str]:
        return list(self.series.keys())
    
    @property
    def num_variaveis(self) -> int:
        return len(self.series)
    
    @property
    def num_observacoes(self) -> int:
        return len(self.indice_temporal)
    
    def obter_matriz(self) -> np.ndarray:
        return np.column_stack([self.series[n].valores for n in self.nomes_variaveis])

@dataclass
class Previsao:
    datas: np.ndarray
    valores_previstos: np.ndarray
    intervalo_inferior: np.ndarray
    intervalo_superior: np.ndarray
    nivel_confianca: float
    modelo_origem: str
    data_geracao: datetime = field(default_factory=datetime.now)
    
    @property
    def horizonte(self) -> int:
        return len(self.valores_previstos)

@dataclass
class PrevisaoEnsemble:
    previsao_combinada: Previsao
    previsoes_individuais: Dict[str, Previsao]
    pesos: Dict[str, float]
    metodo_combinacao: str

@dataclass
class ResultadoBacktest:
    data_teste: datetime
    valor_real: float
    valor_previsto: float
    intervalo_inferior: float
    intervalo_superior: float
    erro: float
    erro_percentual: float
    dentro_intervalo: bool

@dataclass
class RelatorioBacktesting:
    modelo: str
    resultados: List[ResultadoBacktest]
    metricas: Dict[str, float]
    configuracao: Dict[str, Any]
    data_inicio: datetime
    data_fim: datetime
    tempo_execucao_segundos: float
    
    @property
    def taxa_cobertura(self) -> float:
        dentro = sum(1 for r in self.resultados if r.dentro_intervalo)
        return dentro / len(self.resultados)

@dataclass
class AnaliseResiduos:
    residuos: np.ndarray
    media: float
    variancia: float
    desvio_padrao: float
    assimetria: float
    curtose: float
    estatistica_jarque_bera: float
    p_valor_jarque_bera: float
    estatistica_shapiro: float
    p_valor_shapiro: float
    estatistica_ljung_box: np.ndarray
    p_valores_ljung_box: np.ndarray
    estatistica_durbin_watson: float
    estatistica_arch: float
    p_valor_arch: float
    residuos_normais: bool
    residuos_independentes: bool
    residuos_homocedasticos: bool
    
    @property
    def residuos_adequados(self) -> bool:
        return all([self.residuos_normais, self.residuos_independentes, self.residuos_homocedasticos])

@dataclass
class AnaliseVolatilidade:
    serie_nome: str
    volatilidade_realizada: np.ndarray
    volatilidade_condicional: np.ndarray
    volatilidade_implicita: Optional[np.ndarray]
    vix_correlacao: Optional[float]
    vol_media: float
    vol_mediana: float
    vol_maxima: float
    vol_minima: float
    num_clusters_alta_vol: int
    duracao_media_cluster: float
    leverage_effect: float
    news_impact_curve: Optional[np.ndarray]

class ModeloBase(ABC):
    @abstractmethod
    def ajustar(self, dados: np.ndarray, **kwargs) -> None:
        pass
    
    @abstractmethod
    def prever(self, horizonte: int, **kwargs) -> Previsao:
        pass
    
    @abstractmethod
    def obter_parametros(self) -> Dict[str, Any]:
        pass
    
    @abstractmethod
    def obter_metricas_ajuste(self) -> Dict[str, float]:
        pass

class ModeloSerieTemporal(ModeloBase):
    @abstractmethod
    def diagnostico_residuos(self) -> AnaliseResiduos:
        pass
    
    @abstractmethod
    def calcular_intervalos_confianca(self, previsoes: np.ndarray, nivel: float) -> Tuple[np.ndarray, np.ndarray]:
        pass

class ModeloVolatilidade(ModeloBase):
    @abstractmethod
    def obter_volatilidade_condicional(self) -> np.ndarray:
        pass
    
    @abstractmethod
    def simular_trajetorias(self, horizonte: int, num_simulacoes: int) -> np.ndarray:
        pass

@dataclass
class Resultado(Generic[T]):
    valor: T
    sucesso: bool
    mensagem: str
    tempo_execucao: float
    metadados: Dict[str, Any] = field(default_factory=dict)
    
    @classmethod
    def sucesso_resultado(cls, valor: T, tempo: float = 0.0) -> 'Resultado[T]':
        return cls(valor=valor, sucesso=True, mensagem="OK", tempo_execucao=tempo)
    
    @classmethod
    def falha_resultado(cls, mensagem: str, tempo: float = 0.0) -> 'Resultado[T]':
        return cls(valor=None, sucesso=False, mensagem=mensagem, tempo_execucao=tempo)

if __name__ == "__main__":
    datas = np.array([datetime(2024, 1, i) for i in range(1, 32)])
    valores = np.random.randn(31) * 0.1 + 5.0
    serie = SerieTemporal(nome="USD/BRL", valores=valores, datas=datas, frequencia="D", unidade="BRL", fonte="BCB")
    print(f"Série: {serie.nome}, Tamanho: {serie.tamanho}, Média: {serie.media:.4f}")
