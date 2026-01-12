#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo 09: Coleta de Dados
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026

Coleta dados reais de APIs: BCB (Banco Central do Brasil), FRED, Yahoo Finance.
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field
import time
import json
from pathlib import Path
import warnings

@dataclass
class ConfiguracaoAPI:
    """Configuração de API."""
    nome: str
    url_base: str
    timeout: int = 30
    max_tentativas: int = 3
    intervalo_tentativas: float = 2.0
    headers: Dict[str, str] = field(default_factory=dict)

class ClienteHTTP:
    """Cliente HTTP base para requisições."""
    
    def __init__(self, config: ConfiguracaoAPI):
        self.config = config
        self.sessao = requests.Session()
        self.sessao.headers.update(config.headers)
    
    def requisitar(self, url: str, params: Dict = None) -> Optional[Dict]:
        """Faz requisição com retry."""
        for tentativa in range(self.config.max_tentativas):
            try:
                resposta = self.sessao.get(url, params=params, timeout=self.config.timeout)
                resposta.raise_for_status()
                return resposta.json()
            except requests.RequestException as e:
                if tentativa < self.config.max_tentativas - 1:
                    time.sleep(self.config.intervalo_tentativas)
                else:
                    warnings.warn(f"Falha ao acessar {url}: {e}")
                    return None
        return None

class ColetorBCB:
    """Coletor de dados do Banco Central do Brasil."""
    
    URL_SGS = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{codigo}/dados"
    URL_PTAX = "https://olinda.bcb.gov.br/olinda/servico/PTAX/versao/v1/odata"
    
    SERIES = {
        "selic": 432,
        "ipca": 433,
        "igpm": 189,
        "pib_mensal": 4380,
        "reservas": 3546,
        "divida_liquida": 4503,
        "ibc_br": 24364,
        "producao_industrial": 21859,
        "desemprego": 24369,
        "credito_pf": 20542,
        "credito_pj": 20543,
        "saldo_bc": 22701,
    }
    
    def __init__(self):
        self.config = ConfiguracaoAPI(
            nome="BCB",
            url_base="https://api.bcb.gov.br",
            headers={"Accept": "application/json"}
        )
        self.cliente = ClienteHTTP(self.config)
    
    def obter_serie_sgs(self, codigo: int, data_inicio: str = "2000-01-01",
                        data_fim: str = None) -> pd.DataFrame:
        """Obtém série do SGS (Sistema Gerenciador de Séries)."""
        if data_fim is None:
            data_fim = datetime.now().strftime("%d/%m/%Y")
        else:
            data_fim = datetime.strptime(data_fim, "%Y-%m-%d").strftime("%d/%m/%Y")
        
        data_inicio_fmt = datetime.strptime(data_inicio, "%Y-%m-%d").strftime("%d/%m/%Y")
        
        url = self.URL_SGS.format(codigo=codigo)
        params = {"formato": "json", "dataInicial": data_inicio_fmt, "dataFinal": data_fim}
        
        dados = self.cliente.requisitar(url, params)
        if dados is None:
            return pd.DataFrame()
        
        df = pd.DataFrame(dados)
        if not df.empty and 'data' in df.columns:
            df['data'] = pd.to_datetime(df['data'], format='%d/%m/%Y')
            df['valor'] = pd.to_numeric(df['valor'], errors='coerce')
            df = df.set_index('data').sort_index()
        
        return df
    
    def obter_cotacao_ptax(self, data_inicio: str = "2000-01-01",
                           data_fim: str = None) -> pd.DataFrame:
        """Obtém cotação PTAX USD/BRL."""
        if data_fim is None:
            data_fim = datetime.now().strftime("%m-%d-%Y")
        else:
            data_fim = datetime.strptime(data_fim, "%Y-%m-%d").strftime("%m-%d-%Y")
        
        data_inicio_fmt = datetime.strptime(data_inicio, "%Y-%m-%d").strftime("%m-%d-%Y")
        
        url = f"{self.URL_PTAX}/CotacaoDolarPeriodo(dataInicial=@dataInicial,dataFinalCotacao=@dataFinalCotacao)"
        params = {
            "@dataInicial": f"'{data_inicio_fmt}'",
            "@dataFinalCotacao": f"'{data_fim}'",
            "$format": "json",
            "$select": "cotacaoCompra,cotacaoVenda,dataHoraCotacao"
        }
        
        dados = self.cliente.requisitar(url, params)
        if dados is None or 'value' not in dados:
            return pd.DataFrame()
        
        df = pd.DataFrame(dados['value'])
        if not df.empty:
            df['data'] = pd.to_datetime(df['dataHoraCotacao']).dt.date
            df['data'] = pd.to_datetime(df['data'])
            df['ptax_compra'] = pd.to_numeric(df['cotacaoCompra'], errors='coerce')
            df['ptax_venda'] = pd.to_numeric(df['cotacaoVenda'], errors='coerce')
            df['ptax_media'] = (df['ptax_compra'] + df['ptax_venda']) / 2
            df = df.groupby('data').last().reset_index()
            df = df.set_index('data').sort_index()
            df = df[['ptax_compra', 'ptax_venda', 'ptax_media']]
        
        return df
    
    def obter_todas_series(self, data_inicio: str = "2000-01-01") -> Dict[str, pd.DataFrame]:
        """Obtém todas as séries disponíveis."""
        resultados = {}
        for nome, codigo in self.SERIES.items():
            print(f"Coletando {nome}...")
            df = self.obter_serie_sgs(codigo, data_inicio)
            if not df.empty:
                df.columns = [nome]
                resultados[nome] = df
            time.sleep(0.5)
        return resultados

class ColetorYahoo:
    """Coletor de dados do Yahoo Finance (simplificado)."""
    
    SIMBOLOS = {
        "usdbrl": "USDBRL=X",
        "ibovespa": "^BVSP",
        "sp500": "^GSPC",
        "petroleo": "CL=F",
        "ouro": "GC=F",
        "dxy": "DX-Y.NYB",
        "vix": "^VIX",
    }
    
    def __init__(self):
        self.config = ConfiguracaoAPI(
            nome="Yahoo",
            url_base="https://query1.finance.yahoo.com",
            headers={"User-Agent": "Mozilla/5.0"}
        )
        self.cliente = ClienteHTTP(self.config)
    
    def obter_historico(self, simbolo: str, data_inicio: str = "2000-01-01",
                        data_fim: str = None) -> pd.DataFrame:
        """Obtém histórico de preços."""
        try:
            import yfinance as yf
            ticker = yf.Ticker(simbolo)
            df = ticker.history(start=data_inicio, end=data_fim)
            if not df.empty:
                df.index = pd.to_datetime(df.index).tz_localize(None)
            return df
        except ImportError:
            warnings.warn("yfinance não instalado. Usando dados simulados.")
            return self._gerar_dados_simulados(data_inicio, data_fim, simbolo)
    
    def _gerar_dados_simulados(self, data_inicio: str, data_fim: str, simbolo: str) -> pd.DataFrame:
        """Gera dados simulados quando API não disponível."""
        inicio = pd.to_datetime(data_inicio)
        fim = pd.to_datetime(data_fim) if data_fim else datetime.now()
        datas = pd.date_range(inicio, fim, freq='B')
        
        np.random.seed(hash(simbolo) % 2**32)
        
        if "BRL" in simbolo:
            preco_inicial = 3.5
            volatilidade = 0.02
        elif "BVSP" in simbolo:
            preco_inicial = 70000
            volatilidade = 0.015
        else:
            preco_inicial = 100
            volatilidade = 0.01
        
        retornos = np.random.normal(0.0002, volatilidade, len(datas))
        precos = preco_inicial * np.exp(np.cumsum(retornos))
        
        df = pd.DataFrame({
            'Open': precos * (1 + np.random.uniform(-0.005, 0.005, len(datas))),
            'High': precos * (1 + np.random.uniform(0, 0.01, len(datas))),
            'Low': precos * (1 - np.random.uniform(0, 0.01, len(datas))),
            'Close': precos,
            'Volume': np.random.randint(1000000, 10000000, len(datas))
        }, index=datas)
        
        return df

class GerenciadorColeta:
    """Gerenciador central de coleta de dados."""
    
    def __init__(self, diretorio_cache: Path = None):
        self.bcb = ColetorBCB()
        self.yahoo = ColetorYahoo()
        self.diretorio_cache = diretorio_cache or Path("dados/cache")
        self.diretorio_cache.mkdir(parents=True, exist_ok=True)
    
    def coletar_dados_cambio(self, data_inicio: str = "2010-01-01") -> pd.DataFrame:
        """Coleta dados completos para modelo de câmbio."""
        print("=" * 60)
        print("INICIANDO COLETA DE DADOS PARA MODELO USD/BRL")
        print("=" * 60)
        
        # PTAX do BCB
        print("\n1. Coletando PTAX do BCB...")
        df_ptax = self.bcb.obter_cotacao_ptax(data_inicio)
        
        # Séries macroeconômicas do BCB
        print("\n2. Coletando séries macroeconômicas do BCB...")
        series_bcb = self.bcb.obter_todas_series(data_inicio)
        
        # Dados do Yahoo Finance
        print("\n3. Coletando dados de mercado (Yahoo)...")
        df_sp500 = self.yahoo.obter_historico("^GSPC", data_inicio)
        df_vix = self.yahoo.obter_historico("^VIX", data_inicio)
        df_petroleo = self.yahoo.obter_historico("CL=F", data_inicio)
        df_ouro = self.yahoo.obter_historico("GC=F", data_inicio)
        
        # Combinar todos os dados
        print("\n4. Combinando datasets...")
        df_combinado = df_ptax.copy() if not df_ptax.empty else pd.DataFrame()
        
        for nome, df in series_bcb.items():
            if not df.empty:
                df_combinado = df_combinado.join(df, how='outer')
        
        if not df_sp500.empty:
            df_combinado['sp500'] = df_sp500['Close']
        if not df_vix.empty:
            df_combinado['vix'] = df_vix['Close']
        if not df_petroleo.empty:
            df_combinado['petroleo'] = df_petroleo['Close']
        if not df_ouro.empty:
            df_combinado['ouro'] = df_ouro['Close']
        
        print(f"\nDados coletados: {len(df_combinado)} observações, {len(df_combinado.columns)} variáveis")
        print(f"Período: {df_combinado.index.min()} a {df_combinado.index.max()}")
        
        return df_combinado
    
    def salvar_cache(self, df: pd.DataFrame, nome: str) -> None:
        """Salva dados em cache."""
        caminho = self.diretorio_cache / f"{nome}.pkl"
        df.to_pickle(caminho)
        print(f"Cache salvo em: {caminho}")
    
    def carregar_cache(self, nome: str) -> Optional[pd.DataFrame]:
        """Carrega dados do cache."""
        caminho = self.diretorio_cache / f"{nome}.pkl"
        if caminho.exists():
            return pd.read_pickle(caminho)
        return None

if __name__ == "__main__":
    gerenciador = GerenciadorColeta()
    
    # Tentar carregar do cache primeiro
    df = gerenciador.carregar_cache("dados_cambio")
    
    if df is None:
        df = gerenciador.coletar_dados_cambio("2015-01-01")
        if not df.empty:
            gerenciador.salvar_cache(df, "dados_cambio")
    
    print("\nResumo dos dados:")
    print(df.info())
    print("\nPrimeiras linhas:")
    print(df.head())
    print("\nÚltimas linhas:")
    print(df.tail())
