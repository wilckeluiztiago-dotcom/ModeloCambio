#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo 29-30: Visualização e Relatórios
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import warnings

try:
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.figure import Figure
    MATPLOTLIB_DISPONIVEL = True
except ImportError:
    MATPLOTLIB_DISPONIVEL = False

try:
    import seaborn as sns
    SEABORN_DISPONIVEL = True
except ImportError:
    SEABORN_DISPONIVEL = False

@dataclass
class ConfiguracaoVisualizacao:
    largura: int = 14
    altura: int = 8
    dpi: int = 150
    estilo: str = 'seaborn-v0_8-whitegrid'
    paleta: str = 'husl'
    formato_saida: str = 'png'

class Visualizador:
    """Gerador de visualizações para o modelo de câmbio."""
    
    def __init__(self, config: ConfiguracaoVisualizacao = None, diretorio_saida: Path = None):
        self.config = config or ConfiguracaoVisualizacao()
        self.diretorio_saida = diretorio_saida or Path("graficos")
        self.diretorio_saida.mkdir(parents=True, exist_ok=True)
        
        if MATPLOTLIB_DISPONIVEL:
            try:
                plt.style.use(self.config.estilo)
            except:
                pass
    
    def _criar_figura(self, nrows: int = 1, ncols: int = 1) -> Tuple:
        if not MATPLOTLIB_DISPONIVEL:
            return None, None
        fig, ax = plt.subplots(nrows, ncols, figsize=(self.config.largura, self.config.altura))
        return fig, ax
    
    def _salvar(self, fig, nome: str) -> Path:
        caminho = self.diretorio_saida / f"{nome}.{self.config.formato_saida}"
        fig.savefig(caminho, dpi=self.config.dpi, bbox_inches='tight')
        plt.close(fig)
        print(f"Gráfico salvo: {caminho}")
        return caminho
    
    def serie_temporal(self, dados: pd.DataFrame, coluna: str, titulo: str = None) -> Path:
        """Plota série temporal."""
        fig, ax = self._criar_figura()
        if ax is None:
            return None
        
        ax.plot(dados.index, dados[coluna], color='#2E86AB', linewidth=1.5)
        
        # Média móvel
        mm21 = dados[coluna].rolling(21).mean()
        ax.plot(dados.index, mm21, color='#E94F37', linewidth=1, alpha=0.8, label='MM21')
        
        ax.set_title(titulo or f'Série Temporal: {coluna}', fontsize=14, fontweight='bold')
        ax.set_xlabel('Data')
        ax.set_ylabel(coluna)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        return self._salvar(fig, f'serie_{coluna}')
    
    def previsao_vs_real(self, datas, y_real: np.ndarray, y_prev: np.ndarray,
                         ic_inf: np.ndarray = None, ic_sup: np.ndarray = None,
                         titulo: str = "Previsão vs Real") -> Path:
        """Plota previsão contra valores reais."""
        fig, ax = self._criar_figura()
        if ax is None:
            return None
        
        ax.plot(datas, y_real, 'b-', linewidth=2, label='Real', alpha=0.8)
        ax.plot(datas, y_prev, 'r--', linewidth=2, label='Previsto', alpha=0.8)
        
        if ic_inf is not None and ic_sup is not None:
            ax.fill_between(datas, ic_inf, ic_sup, color='red', alpha=0.2, label='IC 95%')
        
        ax.set_title(titulo, fontsize=14, fontweight='bold')
        ax.set_xlabel('Data')
        ax.set_ylabel('Valor')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        return self._salvar(fig, 'previsao_vs_real')
    
    def decomposicao(self, dados: pd.Series, periodo: int = 252) -> Path:
        """Decomposição da série em tendência, sazonalidade e resíduo."""
        try:
            from statsmodels.tsa.seasonal import seasonal_decompose
            decomp = seasonal_decompose(dados.dropna(), period=periodo, extrapolate_trend='freq')
            
            fig, axes = plt.subplots(4, 1, figsize=(self.config.largura, 12))
            
            axes[0].plot(decomp.observed, color='#2E86AB')
            axes[0].set_title('Observado', fontweight='bold')
            
            axes[1].plot(decomp.trend, color='#E94F37')
            axes[1].set_title('Tendência', fontweight='bold')
            
            axes[2].plot(decomp.seasonal, color='#A23B72')
            axes[2].set_title('Sazonalidade', fontweight='bold')
            
            axes[3].plot(decomp.resid, color='#F18F01')
            axes[3].set_title('Resíduo', fontweight='bold')
            
            for ax in axes:
                ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            return self._salvar(fig, 'decomposicao')
        except:
            return None
    
    def acf_pacf(self, serie: np.ndarray, lags: int = 40, nome: str = "serie") -> Path:
        """Plota ACF e PACF."""
        try:
            from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
            
            fig, axes = plt.subplots(1, 2, figsize=(self.config.largura, 5))
            
            plot_acf(serie, lags=lags, ax=axes[0], color='#2E86AB')
            axes[0].set_title('ACF - Autocorrelação', fontweight='bold')
            
            plot_pacf(serie, lags=lags, ax=axes[1], color='#E94F37')
            axes[1].set_title('PACF - Autocorrelação Parcial', fontweight='bold')
            
            plt.tight_layout()
            return self._salvar(fig, f'acf_pacf_{nome}')
        except:
            return None
    
    def volatilidade(self, datas, volatilidade: np.ndarray, preco: np.ndarray = None) -> Path:
        """Plota volatilidade condicional."""
        fig, axes = plt.subplots(2, 1, figsize=(self.config.largura, 8))
        
        if preco is not None:
            axes[0].plot(datas, preco, color='#2E86AB', linewidth=1)
            axes[0].set_title('Preço', fontweight='bold')
            axes[0].grid(True, alpha=0.3)
        
        axes[1].fill_between(datas, 0, volatilidade * 100, color='#E94F37', alpha=0.6)
        axes[1].plot(datas, volatilidade * 100, color='#A23B72', linewidth=1)
        axes[1].set_title('Volatilidade Condicional (% anualizada)', fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return self._salvar(fig, 'volatilidade_garch')
    
    def irf(self, respostas: np.ndarray, nomes: List[str], titulo: str = "Impulso-Resposta") -> Path:
        """Plota funções impulso-resposta."""
        periodos, k, _ = respostas.shape
        
        fig, axes = plt.subplots(k, k, figsize=(self.config.largura, self.config.largura))
        
        for i in range(k):
            for j in range(k):
                ax = axes[i, j] if k > 1 else axes
                ax.plot(range(periodos), respostas[:, i, j], color='#2E86AB', linewidth=2)
                ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
                ax.set_title(f'{nomes[j]} → {nomes[i]}', fontsize=10)
                ax.grid(True, alpha=0.3)
        
        plt.suptitle(titulo, fontsize=14, fontweight='bold')
        plt.tight_layout()
        return self._salvar(fig, 'irf')
    
    def heatmap_correlacao(self, df: pd.DataFrame, titulo: str = "Correlações") -> Path:
        """Heatmap de correlações."""
        fig, ax = self._criar_figura()
        if ax is None:
            return None
        
        corr = df.corr()
        
        if SEABORN_DISPONIVEL:
            sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                       square=True, ax=ax, cbar_kws={'shrink': 0.8})
        else:
            im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
            plt.colorbar(im, ax=ax)
            ax.set_xticks(range(len(corr.columns)))
            ax.set_yticks(range(len(corr.columns)))
            ax.set_xticklabels(corr.columns, rotation=45, ha='right')
            ax.set_yticklabels(corr.columns)
        
        ax.set_title(titulo, fontsize=14, fontweight='bold')
        return self._salvar(fig, 'correlacoes')
    
    def residuos(self, residuos: np.ndarray) -> Path:
        """Análise visual dos resíduos."""
        fig, axes = plt.subplots(2, 2, figsize=(self.config.largura, 10))
        
        # Série dos resíduos
        axes[0, 0].plot(residuos, color='#2E86AB', linewidth=0.5)
        axes[0, 0].axhline(0, color='red', linestyle='--')
        axes[0, 0].set_title('Resíduos ao Longo do Tempo', fontweight='bold')
        
        # Histograma
        axes[0, 1].hist(residuos, bins=50, color='#2E86AB', edgecolor='white', density=True)
        x = np.linspace(residuos.min(), residuos.max(), 100)
        from scipy.stats import norm
        pdf = norm.pdf(x, np.mean(residuos), np.std(residuos))
        axes[0, 1].plot(x, pdf, 'r-', linewidth=2, label='Normal')
        axes[0, 1].set_title('Distribuição dos Resíduos', fontweight='bold')
        axes[0, 1].legend()
        
        # QQ-plot
        from scipy import stats
        stats.probplot(residuos, dist="norm", plot=axes[1, 0])
        axes[1, 0].set_title('Q-Q Plot', fontweight='bold')
        
        # ACF dos resíduos
        n = len(residuos)
        lags = min(40, n // 4)
        acf = np.correlate(residuos, residuos, mode='full')[n-1:n+lags]
        acf = acf / acf[0]
        axes[1, 1].bar(range(lags), acf[1:], color='#2E86AB')
        axes[1, 1].axhline(1.96/np.sqrt(n), color='red', linestyle='--')
        axes[1, 1].axhline(-1.96/np.sqrt(n), color='red', linestyle='--')
        axes[1, 1].set_title('ACF dos Resíduos', fontweight='bold')
        
        plt.tight_layout()
        return self._salvar(fig, 'diagnostico_residuos')
    
    def dashboard_previsao(self, dados: Dict) -> Path:
        """Dashboard completo de previsão."""
        fig = plt.figure(figsize=(16, 12))
        
        # Layout
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # Série principal
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(dados.get('datas', []), dados.get('real', []), 'b-', label='Real')
        ax1.plot(dados.get('datas_prev', []), dados.get('previsao', []), 'r--', label='Previsão')
        ax1.set_title('USD/BRL - Previsão Híbrida ARIMAX/VECM', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Volatilidade
        ax2 = fig.add_subplot(gs[1, :2])
        if 'volatilidade' in dados:
            ax2.fill_between(range(len(dados['volatilidade'])), 0, dados['volatilidade']*100, 
                            color='#E94F37', alpha=0.5)
            ax2.set_title('Volatilidade GARCH', fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # Pesos dos modelos
        ax3 = fig.add_subplot(gs[1, 2])
        if 'pesos' in dados:
            nomes = list(dados['pesos'].keys())
            valores = list(dados['pesos'].values())
            ax3.pie(valores, labels=nomes, autopct='%1.1f%%', colors=['#2E86AB', '#E94F37', '#A23B72'])
            ax3.set_title('Pesos do Ensemble', fontweight='bold')
        
        # Métricas
        ax4 = fig.add_subplot(gs[2, :])
        ax4.axis('off')
        if 'metricas' in dados:
            texto = "Métricas de Performance:\n"
            for nome, valor in dados['metricas'].items():
                texto += f"{nome}: {valor:.4f}   "
            ax4.text(0.5, 0.5, texto, ha='center', va='center', fontsize=12,
                    transform=ax4.transAxes, bbox=dict(boxstyle='round', facecolor='lightgray'))
        
        return self._salvar(fig, 'dashboard')

if __name__ == "__main__":
    if MATPLOTLIB_DISPONIVEL:
        np.random.seed(42)
        n = 500
        datas = pd.date_range("2020-01-01", periods=n, freq='B')
        
        df = pd.DataFrame({
            'cambio': np.random.randn(n).cumsum() + 5,
            'selic': np.random.randn(n).cumsum() + 10,
            'vix': np.abs(np.random.randn(n).cumsum() + 20)
        }, index=datas)
        
        viz = Visualizador()
        
        viz.serie_temporal(df, 'cambio', 'Taxa de Câmbio USD/BRL')
        viz.heatmap_correlacao(df)
        viz.residuos(np.random.randn(n))
        
        print("Gráficos gerados com sucesso!")
    else:
        print("Matplotlib não disponível")
