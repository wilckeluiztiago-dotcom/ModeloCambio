#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo 01: Configuração Global do Sistema
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026

Este módulo contém todas as configurações globais, constantes matemáticas,
parâmetros de modelo e definições de caminhos utilizados em todo o sistema.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Union
from enum import Enum, auto
from pathlib import Path
import os
import json
from datetime import datetime, timedelta
import numpy as np

# =============================================================================
# CONSTANTES MATEMÁTICAS E FÍSICAS
# =============================================================================

class ConstantesMatematicas:
    """Constantes matemáticas utilizadas nos cálculos estatísticos."""
    
    PI: float = 3.141592653589793238462643383279502884197
    EULER: float = 2.718281828459045235360287471352662497757
    RAIZ_2: float = 1.414213562373095048801688724209698078569
    RAIZ_2_PI: float = 2.506628274631000502415765284811045253006
    LOG_2: float = 0.693147180559945309417232121458176568075
    GAMMA_EULER: float = 0.577215664901532860606512090082402431042
    
    # Valores críticos para testes estatísticos
    Z_90: float = 1.645
    Z_95: float = 1.960
    Z_99: float = 2.576
    Z_999: float = 3.291
    
    # Valores críticos para teste ADF (sem constante, com constante, com tendência)
    ADF_CRITICO_1PCT: Tuple[float, float, float] = (-2.58, -3.43, -3.96)
    ADF_CRITICO_5PCT: Tuple[float, float, float] = (-1.95, -2.86, -3.41)
    ADF_CRITICO_10PCT: Tuple[float, float, float] = (-1.62, -2.57, -3.12)
    
    # Valores críticos para teste KPSS
    KPSS_CRITICO_1PCT: float = 0.739
    KPSS_CRITICO_5PCT: float = 0.463
    KPSS_CRITICO_10PCT: float = 0.347
    
    # Valores críticos para teste Johansen (trace e max eigenvalue)
    JOHANSEN_TRACE_90: List[float] = [2.69, 13.33, 26.79, 43.95]
    JOHANSEN_TRACE_95: List[float] = [3.84, 15.41, 29.68, 47.21]
    JOHANSEN_TRACE_99: List[float] = [6.51, 20.04, 35.65, 54.46]


# =============================================================================
# ENUMERAÇÕES PARA TIPOS DE MODELO
# =============================================================================

class TipoModelo(Enum):
    """Tipos de modelos disponíveis no sistema."""
    ARIMA = auto()
    ARIMAX = auto()
    VAR = auto()
    VECM = auto()
    GARCH = auto()
    EGARCH = auto()
    GJR_GARCH = auto()
    LSTM = auto()
    GRU = auto()
    HIBRIDO = auto()
    ENSEMBLE = auto()


class TipoNormalizacao(Enum):
    """Tipos de normalização disponíveis."""
    NENHUM = auto()
    MIN_MAX = auto()
    Z_SCORE = auto()
    ROBUSTO = auto()
    LOG = auto()
    LOG_RETORNO = auto()
    DIFERENCA = auto()


class TipoDivisao(Enum):
    """Tipos de divisão de dados para validação."""
    HOLDOUT = auto()
    TEMPORAL = auto()
    EXPANDING_WINDOW = auto()
    ROLLING_WINDOW = auto()
    K_FOLD_TEMPORAL = auto()


class FrequenciaDados(Enum):
    """Frequência dos dados temporais."""
    DIARIO = "D"
    SEMANAL = "W"
    MENSAL = "M"
    TRIMESTRAL = "Q"
    ANUAL = "Y"


class FonteDados(Enum):
    """Fontes de dados disponíveis."""
    BCB = "Banco Central do Brasil"
    FRED = "Federal Reserve Economic Data"
    YAHOO = "Yahoo Finance"
    IBGE = "Instituto Brasileiro de Geografia e Estatística"
    IPEADATA = "Instituto de Pesquisa Econômica Aplicada"


# =============================================================================
# CONFIGURAÇÃO DE CAMINHOS
# =============================================================================

@dataclass
class ConfiguracaoCaminhos:
    """Configuração de caminhos do sistema."""
    
    diretorio_raiz: Path = field(default_factory=lambda: Path(__file__).parent.parent)
    
    @property
    def diretorio_dados(self) -> Path:
        return self.diretorio_raiz / "dados"
    
    @property
    def diretorio_dados_brutos(self) -> Path:
        return self.diretorio_dados / "brutos"
    
    @property
    def diretorio_dados_processados(self) -> Path:
        return self.diretorio_dados / "processados"
    
    @property
    def diretorio_cache(self) -> Path:
        return self.diretorio_dados / "cache"
    
    @property
    def diretorio_modelos(self) -> Path:
        return self.diretorio_raiz / "modelos"
    
    @property
    def diretorio_graficos(self) -> Path:
        return self.diretorio_raiz / "graficos"
    
    @property
    def diretorio_relatorios(self) -> Path:
        return self.diretorio_raiz / "relatorios"
    
    @property
    def diretorio_logs(self) -> Path:
        return self.diretorio_raiz / "logs"
    
    def criar_diretorios(self) -> None:
        """Cria todos os diretórios necessários."""
        diretorios = [
            self.diretorio_dados,
            self.diretorio_dados_brutos,
            self.diretorio_dados_processados,
            self.diretorio_cache,
            self.diretorio_modelos,
            self.diretorio_graficos,
            self.diretorio_relatorios,
            self.diretorio_logs,
        ]
        for diretorio in diretorios:
            diretorio.mkdir(parents=True, exist_ok=True)


# =============================================================================
# CONFIGURAÇÃO DE COLETA DE DADOS
# =============================================================================

@dataclass
class ConfiguracaoColetaDados:
    """Configuração para coleta de dados de APIs."""
    
    # URLs das APIs
    url_bcb_ptax: str = "https://olinda.bcb.gov.br/olinda/servico/PTAX/versao/v1/odata"
    url_bcb_sgs: str = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{}/dados"
    url_fred_api: str = "https://api.stlouisfed.org/fred/series/observations"
    url_yahoo_base: str = "https://query1.finance.yahoo.com/v7/finance/download"
    
    # Códigos de séries do BCB (SGS)
    codigo_selic: int = 432  # Taxa SELIC
    codigo_ipca: int = 433  # IPCA acumulado 12 meses
    codigo_pib: int = 4380  # PIB mensal
    codigo_reservas: int = 3546  # Reservas internacionais
    codigo_divida: int = 4503  # Dívida líquida do setor público
    codigo_ibc_br: int = 24364  # IBC-Br
    codigo_producao_industrial: int = 21859  # Produção industrial
    
    # Códigos de séries FRED
    codigo_fed_funds: str = "FEDFUNDS"  # Taxa de juros Fed
    codigo_cpi_usa: str = "CPIAUCSL"  # CPI EUA
    codigo_pib_usa: str = "GDP"  # PIB EUA
    codigo_dxy: str = "DTWEXBGS"  # Índice do dólar
    codigo_vix: str = "VIXCLS"  # Índice de volatilidade
    codigo_sp500: str = "SP500"  # S&P 500
    
    # Símbolos Yahoo Finance
    simbolo_usdbrl: str = "USDBRL=X"
    simbolo_ibov: str = "^BVSP"
    simbolo_petroleo: str = "CL=F"
    simbolo_ouro: str = "GC=F"
    simbolo_cobre: str = "HG=F"
    simbolo_soja: str = "ZS=F"
    
    # Configurações de requisição
    timeout_segundos: int = 30
    max_tentativas: int = 3
    intervalo_tentativas_segundos: int = 5
    user_agent: str = "ModeloCambio/1.0 (Python)"
    
    # Período de dados
    data_inicio: str = "2000-01-01"
    data_fim: Optional[str] = None
    
    @property
    def data_fim_efetiva(self) -> str:
        if self.data_fim is None:
            return datetime.now().strftime("%Y-%m-%d")
        return self.data_fim


# =============================================================================
# CONFIGURAÇÃO DO MODELO ARIMA/ARIMAX
# =============================================================================

@dataclass
class ConfiguracaoARIMA:
    """Configuração para modelos ARIMA e ARIMAX."""
    
    # Limites de busca para parâmetros (p, d, q)
    max_p: int = 8
    max_d: int = 2
    max_q: int = 8
    
    # Limites sazonais (P, D, Q, s)
    max_P: int = 4
    max_D: int = 1
    max_Q: int = 4
    periodo_sazonal: int = 12
    
    # Critérios de seleção
    criterio_selecao: str = "aic"  # aic, bic, hqic
    
    # Configurações de estimação
    metodo_estimacao: str = "lbfgs"  # lbfgs, powell, cg, ncg, basinhopping
    max_iteracoes: int = 500
    tolerancia: float = 1e-8
    
    # Validação
    nivel_confianca: float = 0.95
    horizonte_previsao: int = 30
    
    # Diagnóstico de resíduos
    lags_teste_ljungbox: int = 20
    lags_teste_arch: int = 10


# =============================================================================
# CONFIGURAÇÃO DO MODELO VECM
# =============================================================================

@dataclass
class ConfiguracaoVECM:
    """Configuração para o modelo VECM."""
    
    # Limites para ordem de defasagem
    max_lags: int = 12
    min_lags: int = 1
    
    # Teste de cointegração
    tipo_teste_johansen: str = "trace"  # trace ou max_eig
    tipo_deterministica: str = "ci"  # n, c, lo, li, ci
    
    # Número máximo de relações de cointegração
    max_rank_cointegracao: int = 5
    
    # Critério de seleção de ordem
    criterio_lag: str = "aic"  # aic, bic, hqic, fpe
    
    # Análise de impulso-resposta
    periodos_irf: int = 40
    bootstrap_irf: bool = True
    replicas_bootstrap: int = 1000
    
    # Decomposição de variância
    periodos_fevd: int = 40


# =============================================================================
# CONFIGURAÇÃO DO MODELO GARCH
# =============================================================================

@dataclass
class ConfiguracaoGARCH:
    """Configuração para modelos GARCH."""
    
    # Ordem GARCH
    max_p: int = 4
    max_q: int = 4
    
    # Distribuição de erros
    distribuicao: str = "t"  # normal, t, skewt, ged
    
    # Tipo de modelo de volatilidade
    tipo_vol: str = "Garch"  # Garch, EGarch, GJRGarch, APARCH
    
    # Modelo de média
    tipo_media: str = "ARX"  # Zero, Constant, AR, ARX, HAR
    ordem_ar: int = 1
    
    # Configurações de estimação
    metodo_otimizacao: str = "lbfgs"
    max_iteracoes: int = 1000
    tolerancia: float = 1e-9
    
    # Previsão
    horizonte_previsao: int = 30
    simulacoes_previsao: int = 10000


# =============================================================================
# CONFIGURAÇÃO DO MODELO HÍBRIDO
# =============================================================================

@dataclass
class ConfiguracaoModeloHibrido:
    """Configuração para o modelo híbrido ARIMAX/VECM."""
    
    # Pesos iniciais dos modelos
    peso_arimax: float = 0.4
    peso_vecm: float = 0.4
    peso_garch: float = 0.2
    
    # Método de combinação
    metodo_combinacao: str = "otimizado"  # simples, otimizado, bayesiano
    
    # Janela de otimização de pesos
    janela_otimizacao: int = 252  # dias úteis
    
    # Atualização dinâmica de pesos
    atualizar_pesos_dinamicamente: bool = True
    frequencia_atualizacao: int = 21  # dias úteis (mensal)
    
    # Limite de pesos
    peso_minimo: float = 0.05
    peso_maximo: float = 0.90
    
    # Regularização
    usar_regularizacao: bool = True
    lambda_regularizacao: float = 0.01


# =============================================================================
# CONFIGURAÇÃO DE REDES NEURAIS
# =============================================================================

@dataclass
class ConfiguracaoRedesNeurais:
    """Configuração para modelos de redes neurais."""
    
    # Arquitetura LSTM/GRU
    tipo_celula: str = "LSTM"  # LSTM, GRU
    num_camadas: int = 3
    unidades_por_camada: List[int] = field(default_factory=lambda: [128, 64, 32])
    dropout: float = 0.2
    recurrent_dropout: float = 0.2
    
    # Attention
    usar_attention: bool = True
    tipo_attention: str = "self"  # self, multi_head
    num_heads: int = 4
    
    # Sequência temporal
    tamanho_sequencia: int = 60
    tamanho_saida: int = 1
    
    # Treinamento
    batch_size: int = 32
    epochs: int = 200
    learning_rate: float = 0.001
    early_stopping_patience: int = 20
    reduce_lr_patience: int = 10
    
    # Regularização
    l1_reg: float = 0.0
    l2_reg: float = 0.0001


# =============================================================================
# CONFIGURAÇÃO DE BACKTESTING
# =============================================================================

@dataclass
class ConfiguracaoBacktesting:
    """Configuração para sistema de backtesting."""
    
    # Tipo de validação
    tipo_validacao: TipoDivisao = TipoDivisao.EXPANDING_WINDOW
    
    # Divisão de dados
    proporcao_treino: float = 0.7
    proporcao_validacao: float = 0.15
    proporcao_teste: float = 0.15
    
    # Rolling/Expanding window
    tamanho_janela_treino: int = 252 * 3  # 3 anos
    tamanho_janela_teste: int = 21  # 1 mês
    passo_janela: int = 21  # mover de 1 mês em 1 mês
    
    # Métricas de avaliação
    metricas_principais: List[str] = field(default_factory=lambda: [
        "rmse", "mae", "mape", "smape", "mase", "direcao_acerto"
    ])
    
    # Teste de significância
    teste_diebold_mariano: bool = True
    nivel_significancia: float = 0.05


# =============================================================================
# CONFIGURAÇÃO GLOBAL SINGLETON
# =============================================================================

class ConfiguracaoGlobal:
    """
    Configuração global do sistema.
    Implementada como singleton para garantir consistência.
    """
    
    _instancia: Optional['ConfiguracaoGlobal'] = None
    
    def __new__(cls) -> 'ConfiguracaoGlobal':
        if cls._instancia is None:
            cls._instancia = super().__new__(cls)
            cls._instancia._inicializar()
        return cls._instancia
    
    def _inicializar(self) -> None:
        """Inicializa todas as configurações."""
        self.constantes = ConstantesMatematicas()
        self.caminhos = ConfiguracaoCaminhos()
        self.coleta_dados = ConfiguracaoColetaDados()
        self.arima = ConfiguracaoARIMA()
        self.vecm = ConfiguracaoVECM()
        self.garch = ConfiguracaoGARCH()
        self.modelo_hibrido = ConfiguracaoModeloHibrido()
        self.redes_neurais = ConfiguracaoRedesNeurais()
        self.backtesting = ConfiguracaoBacktesting()
        
        # Configurações gerais
        self.seed_aleatorio: int = 42
        self.precisao_decimal: int = 10
        self.formato_data: str = "%Y-%m-%d"
        self.formato_datetime: str = "%Y-%m-%d %H:%M:%S"
        self.encoding: str = "utf-8"
        
        # Configurações de exibição
        self.casas_decimais_exibicao: int = 6
        self.max_linhas_exibicao: int = 100
        
        # Criar diretórios
        self.caminhos.criar_diretorios()
    
    def configurar_seed(self, seed: int) -> None:
        """Configura a seed para reprodutibilidade."""
        self.seed_aleatorio = seed
        np.random.seed(seed)
    
    def salvar_configuracao(self, caminho: Path) -> None:
        """Salva a configuração atual em arquivo JSON."""
        config_dict = {
            "seed_aleatorio": self.seed_aleatorio,
            "precisao_decimal": self.precisao_decimal,
            "formato_data": self.formato_data,
            "coleta_dados": {
                "data_inicio": self.coleta_dados.data_inicio,
                "data_fim": self.coleta_dados.data_fim_efetiva,
            },
            "arima": {
                "max_p": self.arima.max_p,
                "max_d": self.arima.max_d,
                "max_q": self.arima.max_q,
                "criterio_selecao": self.arima.criterio_selecao,
            },
            "vecm": {
                "max_lags": self.vecm.max_lags,
                "tipo_deterministica": self.vecm.tipo_deterministica,
            },
        }
        with open(caminho, 'w', encoding=self.encoding) as arquivo:
            json.dump(config_dict, arquivo, indent=2, ensure_ascii=False)
    
    def carregar_configuracao(self, caminho: Path) -> None:
        """Carrega configuração de arquivo JSON."""
        with open(caminho, 'r', encoding=self.encoding) as arquivo:
            config_dict = json.load(arquivo)
        
        if "seed_aleatorio" in config_dict:
            self.configurar_seed(config_dict["seed_aleatorio"])
        if "precisao_decimal" in config_dict:
            self.precisao_decimal = config_dict["precisao_decimal"]


# =============================================================================
# FUNÇÃO PARA OBTER CONFIGURAÇÃO GLOBAL
# =============================================================================

def obter_configuracao() -> ConfiguracaoGlobal:
    """Retorna a instância singleton da configuração global."""
    return ConfiguracaoGlobal()


# =============================================================================
# INICIALIZAÇÃO DO MÓDULO
# =============================================================================

if __name__ == "__main__":
    # Teste de inicialização
    config = obter_configuracao()
    print(f"Diretório raiz: {config.caminhos.diretorio_raiz}")
    print(f"Seed aleatório: {config.seed_aleatorio}")
    print(f"Precisão decimal: {config.precisao_decimal}")
    print(f"Max p ARIMA: {config.arima.max_p}")
    print(f"Max lags VECM: {config.vecm.max_lags}")
    print(f"Tipo célula NN: {config.redes_neurais.tipo_celula}")


CONFIGURACAO = obter_configuracao()
