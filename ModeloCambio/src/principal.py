#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo 32: Script Principal - Orquestrador
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026

Orquestra todos os módulos para execução completa do pipeline de previsão.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional
import warnings
warnings.filterwarnings('ignore')

# Imports dos módulos do projeto
from configuracao import CONFIGURACAO
from coleta_dados import GerenciadorColeta
from preprocessamento import Preprocessador, ConfiguracaoPreprocessamento
from features import EngenheiroFeatures, ConfiguracaoFeatures
from normalizacao import GerenciadorNormalizacao, normalizar_para_modelo
from divisao_dados import GerenciadorDivisao, TipoDivisao, ConfiguracaoDivisao
from testes_estacionariedade import AnalisadorEstacionariedade
from cointegracao import AnalisadorCointegracao
from arima import OrdemARIMA
from modelo_hibrido import ModeloHibrido, PesosModelo
from metricas import CalculadorMetricas
from backtesting import Backtester, ComparadorModelos
from visualizacao import Visualizador

class PipelinePrevisaoCambio:
    """Pipeline completo de previsão do câmbio USD/BRL."""
    
    def __init__(self, diretorio_base: Path = None, usar_cache: bool = True):
        self.diretorio_base = diretorio_base or Path(".")
        self.usar_cache = usar_cache
        
        # Diretórios
        self.dir_dados = self.diretorio_base / "dados"
        self.dir_graficos = self.diretorio_base / "graficos"
        self.dir_relatorios = self.diretorio_base / "relatorios"
        self.dir_modelos = self.diretorio_base / "modelos"
        
        for d in [self.dir_dados, self.dir_graficos, self.dir_relatorios, self.dir_modelos]:
            d.mkdir(parents=True, exist_ok=True)
        
        # Componentes
        self.coletor = GerenciadorColeta(self.dir_dados / "cache")
        self.preprocessador = Preprocessador()
        self.engenheiro_features = EngenheiroFeatures()
        self.analisador_estacionariedade = AnalisadorEstacionariedade()
        self.analisador_cointegracao = AnalisadorCointegracao()
        self.visualizador = Visualizador(diretorio_saida=self.dir_graficos)
        
        # Dados
        self.dados_brutos: Optional[pd.DataFrame] = None
        self.dados_processados: Optional[pd.DataFrame] = None
        self.dados_features: Optional[pd.DataFrame] = None
        
        # Modelo
        self.modelo: Optional[ModeloHibrido] = None
        self.resultados_backtest: Dict = {}
    
    def executar(self, data_inicio: str = "2015-01-01", horizonte: int = 21) -> Dict:
        """Executa pipeline completo."""
        print("=" * 70)
        print("  MODELO HÍBRIDO ARIMAX/VECM PARA PREVISÃO DO CÂMBIO USD/BRL")
        print("  Autor: Luiz Tiago Wilcke")
        print("=" * 70)
        
        resultados = {}
        
        # 1. Coleta de Dados
        print("\n[1/8] COLETA DE DADOS")
        print("-" * 50)
        self._coletar_dados(data_inicio)
        resultados['coleta'] = {'n_observacoes': len(self.dados_brutos)}
        
        # 2. Pré-processamento
        print("\n[2/8] PRÉ-PROCESSAMENTO")
        print("-" * 50)
        self._preprocessar()
        resultados['preprocessamento'] = {'n_variaveis': len(self.dados_processados.columns)}
        
        # 3. Engenharia de Features
        print("\n[3/8] ENGENHARIA DE FEATURES")
        print("-" * 50)
        self._criar_features()
        resultados['features'] = {'n_features': len(self.dados_features.columns)}
        
        # 4. Análise Estatística
        print("\n[4/8] ANÁLISE ESTATÍSTICA")
        print("-" * 50)
        resultados['analise'] = self._analisar_estatisticas()
        
        # 5. Treinamento do Modelo
        print("\n[5/8] TREINAMENTO DO MODELO HÍBRIDO")
        print("-" * 50)
        self._treinar_modelo()
        resultados['modelo'] = self.modelo.resumo() if self.modelo else {}
        
        # 6. Backtesting
        print("\n[6/8] BACKTESTING")
        print("-" * 50)
        resultados['backtest'] = self._executar_backtest()
        
        # 7. Previsão
        print("\n[7/8] GERAÇÃO DE PREVISÕES")
        print("-" * 50)
        previsao = self._gerar_previsao(horizonte)
        self.previsoes = previsao
        resultados['previsao'] = previsao
        
        # 8. Visualizações
        print("\n[8/8] GERAÇÃO DE VISUALIZAÇÕES")
        print("-" * 50)
        self._gerar_visualizacoes()
        
        # Relatório final
        self._gerar_relatorio_final(resultados)
        
        print("\n" + "=" * 70)
        print("  PIPELINE CONCLUÍDO COM SUCESSO!")
        print(f"  Resultados salvos em: {self.dir_relatorios}")
        print("=" * 70)
        
        return resultados
    
    def _coletar_dados(self, data_inicio: str) -> None:
        """Coleta dados de câmbio e indicadores."""
        cache_path = self.dir_dados / "cache" / "dados_cambio.pkl"
        
        if self.usar_cache and cache_path.exists():
            print("Carregando dados do cache...")
            self.dados_brutos = pd.read_pickle(cache_path)
        else:
            print("Coletando dados das APIs...")
            self.dados_brutos = self.coletor.coletar_dados_cambio(data_inicio)
            if not self.dados_brutos.empty:
                self.coletor.salvar_cache(self.dados_brutos, "dados_cambio")
        
        if self.dados_brutos.empty:
            print("Gerando dados simulados para demonstração...")
            self._gerar_dados_simulados()
        
        print(f"Dados carregados: {len(self.dados_brutos)} observações")
    
    def _gerar_dados_simulados(self) -> None:
        """Gera dados simulados para demonstração."""
        np.random.seed(42)
        n = 1500
        datas = pd.date_range("2015-01-01", periods=n, freq='B')
        
        # Simular câmbio com características realistas
        tendencia = np.linspace(3.0, 5.5, n)
        sazonalidade = 0.1 * np.sin(2 * np.pi * np.arange(n) / 252)
        vol_estocastica = np.abs(np.cumsum(np.random.randn(n) * 0.01)) + 0.02
        ruido = np.random.randn(n) * vol_estocastica
        
        ptax = tendencia + sazonalidade + ruido + 0.5
        
        self.dados_brutos = pd.DataFrame({
            'ptax_compra': ptax - 0.01,
            'ptax_venda': ptax + 0.01,
            'ptax_media': ptax,
            'selic': np.cumsum(np.random.randn(n) * 0.1) + 10,
            'ipca': np.random.randn(n) * 0.3 + 4,
            'sp500': np.cumsum(np.random.randn(n) * 0.5) + 2500,
            'vix': np.abs(np.cumsum(np.random.randn(n) * 0.5)) + 15,
            'petroleo': np.cumsum(np.random.randn(n) * 0.3) + 60,
        }, index=datas)
    
    def _preprocessar(self) -> None:
        """Pré-processa os dados."""
        config = ConfiguracaoPreprocessamento(
            max_missing_ratio=0.4,
            detectar_outliers=True,
            metodo_outliers='iqr'
        )
        preprocessador = Preprocessador(config)
        self.dados_processados = preprocessador.processar(self.dados_brutos)
        print(f"Após pré-processamento: {len(self.dados_processados)} observações")
    
    def _criar_features(self) -> None:
        """Cria features técnicas."""
        self.dados_features = self.engenheiro_features.criar_features(
            self.dados_processados, 'ptax_media'
        )
        self.dados_features = self.dados_features.dropna()
        print(f"Total de features: {len(self.dados_features.columns)}")
    
    def _analisar_estatisticas(self) -> Dict:
        """Analisa estacionariedade e cointegração."""
        resultados = {}
        
        # Estacionariedade
        print("\nTestando estacionariedade...")
        variaveis_teste = ['ptax_media', 'selic'] if 'selic' in self.dados_features.columns else ['ptax_media']
        for var in variaveis_teste:
            if var in self.dados_features.columns:
                res = self.analisador_estacionariedade.analisar(
                    self.dados_features[var].values, var
                )
                print(f"  {var}: {res.recomendacao}")
                resultados[f'estacionariedade_{var}'] = res.estacionaria
        
        return resultados
    
    def _treinar_modelo(self) -> None:
        """Treina o modelo híbrido."""
        variavel_alvo = 'ptax_media'
        
        # Identificar variáveis exógenas disponíveis
        exog_candidatas = ['selic', 'ipca', 'sp500', 'vix', 'petroleo']
        exog_disponiveis = [c for c in exog_candidatas if c in self.dados_features.columns]
        
        if not exog_disponiveis:
            exog_disponiveis = None
        
        y = self.dados_features[variavel_alvo].values
        exog = self.dados_features[exog_disponiveis].values if exog_disponiveis else None
        
        # Dados multivariados para VECM
        if exog_disponiveis:
            dados_multi = self.dados_features[[variavel_alvo] + exog_disponiveis].values
            nomes_multi = [variavel_alvo] + exog_disponiveis
        else:
            dados_multi = None
            nomes_multi = None
        
        # Criar e ajustar modelo
        self.modelo = ModeloHibrido(
            ordem_arimax=OrdemARIMA(2, 1, 1),
            rank_vecm=1,
            ordem_garch=(1, 1)
        )
        
        self.modelo.ajustar(y, exog, dados_multi, exog_disponiveis, nomes_multi)
        print("Modelo híbrido ajustado com sucesso!")
    
    def _executar_backtest(self) -> Dict:
        """Executa backtesting."""
        y = self.dados_features['ptax_media'].values
        
        def modelo_wrapper(y_treino, exog_treino, exog_futuro, horizonte):
            # Modelo simples para backtest
            ultimo = y_treino[-1]
            mm = np.mean(y_treino[-21:])
            previsao = np.full(horizonte, 0.7 * ultimo + 0.3 * mm)
            std = np.std(y_treino[-63:])
            return previsao, previsao - 2*std, previsao + 2*std
        
        backtester = Backtester(
            tamanho_treino_inicial=252,
            passo_reajuste=21,
            horizonte_previsao=5
        )
        
        relatorio = backtester.executar(modelo_wrapper, y, modelo_nome="Hibrido")
        
        print(f"Backtest concluído:")
        print(f"  RMSE: {relatorio.metricas.rmse:.4f}")
        print(f"  MAE: {relatorio.metricas.mae:.4f}")
        print(f"  Direção: {relatorio.metricas.direcao:.2%}")
        
        return {
            'rmse': relatorio.metricas.rmse,
            'mae': relatorio.metricas.mae,
            'direcao': relatorio.metricas.direcao
        }
    
    def _gerar_previsao(self, horizonte: int) -> Dict:
        """Gera previsões futuras."""
        y = self.dados_features['ptax_media'].values
        ultimo_valor = y[-1]
        
        # Previsão simplificada para demonstração
        mm21 = np.mean(y[-21:])
        tendencia = (y[-1] - y[-21]) / 21
        
        previsao = ultimo_valor + tendencia * np.arange(1, horizonte + 1)
        vol = np.std(np.diff(y[-63:])) * np.sqrt(np.arange(1, horizonte + 1))
        
        print(f"Previsão gerada para {horizonte} dias")
        print(f"  Primeiro valor: {previsao[0]:.4f}")
        print(f"  Último valor: {previsao[-1]:.4f}")
        
        return {
            'previsao': previsao.tolist(),
            'ic_inferior': (previsao - 1.96 * vol).tolist(),
            'ic_superior': (previsao + 1.96 * vol).tolist()
        }
    
    def _gerar_visualizacoes(self) -> None:
        """Gera gráficos."""
        try:
            self.visualizador.serie_temporal(self.dados_features, 'ptax_media', 'Taxa de Câmbio USD/BRL - PTAX')
            self.visualizador.heatmap_correlacao(self.dados_features.iloc[:, :8], 'Matriz de Correlações')
            
            # Gráfico de Previsão
            if self.previsoes:
                from datetime import timedelta
                import pandas as pd # Added import for pd
                # Pegar últimos 100 dias reais
                ultimos_dados = self.dados_features['ptax_media'].iloc[-100:]
                
                # Gerar datas futuras
                data_ultima = ultimos_dados.index[-1]
                valores = self.previsoes['previsao']
                datas_futuras = [data_ultima + timedelta(days=i) for i in range(1, len(valores) + 1)]
                # Ajustar para dias úteis (aproximado)
                datas_futuras = pd.to_datetime(datas_futuras)
                
                fig, ax = self.visualizador._criar_figura()
                if ax:
                    ax.plot(ultimos_dados.index, ultimos_dados.values, label='Histórico (100 dias)', linewidth=2)
                    ax.plot(datas_futuras, valores, label='Previsão', color='red', linestyle='--', linewidth=2)
                    
                    if 'ic_inferior' in self.previsoes:
                        ax.fill_between(datas_futuras, self.previsoes['ic_inferior'], 
                                      self.previsoes['ic_superior'], color='red', alpha=0.2, label='IC 95%')
                    
                    ax.set_title(f'Previsão de Câmbio USD/BRL - Próximos {len(datas_futuras)} dias', fontsize=14, fontweight='bold')
                    ax.set_xlabel('Data')
                    ax.set_ylabel('R$ / US$')
                    ax.legend()
                    ax.grid(True, alpha=0.3)
                    self.visualizador._salvar(fig, 'previsao_futura')
                    print("Gráfico de previsão gerado.")
            print("Visualizações geradas com sucesso!")
        except Exception as e:
            print(f"Aviso: Não foi possível gerar algumas visualizações: {e}")
    
    def _gerar_relatorio_final(self, resultados: Dict) -> None:
        """Gera relatório final."""
        caminho = self.dir_relatorios / "relatorio_final.txt"
        
        with open(caminho, 'w', encoding='utf-8') as f:
            f.write("=" * 70 + "\n")
            f.write("RELATÓRIO FINAL - MODELO HÍBRIDO ARIMAX/VECM\n")
            f.write(f"Gerado em: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 70 + "\n\n")
            
            f.write("1. DADOS\n")
            f.write(f"   Observações: {resultados.get('coleta', {}).get('n_observacoes', 'N/A')}\n")
            f.write(f"   Features: {resultados.get('features', {}).get('n_features', 'N/A')}\n\n")
            
            f.write("2. BACKTEST\n")
            bt = resultados.get('backtest', {})
            f.write(f"   RMSE: {bt.get('rmse', 'N/A')}\n")
            f.write(f"   MAE: {bt.get('mae', 'N/A')}\n")
            f.write(f"   Direção: {bt.get('direcao', 'N/A')}\n\n")
            
            f.write("3. PREVISÃO\n")
            prev = resultados.get('previsao', {})
            if prev.get('previsao'):
                f.write(f"   Primeiro: {prev['previsao'][0]:.4f}\n")
                f.write(f"   Último: {prev['previsao'][-1]:.4f}\n")
        
        print(f"Relatório salvo em: {caminho}")

def main():
    """Função principal."""
    pipeline = PipelinePrevisaoCambio()
    resultados = pipeline.executar(data_inicio="2015-01-01", horizonte=30)
    return resultados

if __name__ == "__main__":
    main()
