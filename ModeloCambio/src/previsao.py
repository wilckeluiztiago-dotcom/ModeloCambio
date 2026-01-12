#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo 31: Engine de Previsão
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
from datetime import datetime
import warnings

from arima import OrdemARIMA
from modelo_hibrido import ModeloHibrido, PesosModelo
from metricas import CalculadorMetricas, MetricasPrevisao
from visualizacao import Visualizador

@dataclass
class ConfiguracaoPrevisao:
    horizonte_curto: int = 5
    horizonte_medio: int = 21
    horizonte_longo: int = 63
    nivel_confianca: float = 0.95
    incluir_cenarios: bool = True
    num_simulacoes: int = 1000

@dataclass
class ResultadoPrevisao:
    datas_previsao: np.ndarray
    previsao_central: np.ndarray
    intervalo_inferior: np.ndarray
    intervalo_superior: np.ndarray
    volatilidade_prevista: np.ndarray
    cenario_otimista: Optional[np.ndarray]
    cenario_pessimista: Optional[np.ndarray]
    modelo_utilizado: str
    metricas_insample: Optional[MetricasPrevisao]
    timestamp_geracao: datetime

class EnginePrevisao:
    """Engine unificado de previsão."""
    
    def __init__(self, config: ConfiguracaoPrevisao = None):
        self.config = config or ConfiguracaoPrevisao()
        self.modelo_hibrido: Optional[ModeloHibrido] = None
        self.ultimo_resultado: Optional[ResultadoPrevisao] = None
        self._dados_treino = None
        self._metricas_historico: List[MetricasPrevisao] = []
    
    def treinar(self, dados: pd.DataFrame, variavel_alvo: str = 'ptax_media',
                variaveis_exogenas: List[str] = None) -> Dict:
        """Treina o modelo híbrido."""
        print("=" * 60)
        print("TREINANDO ENGINE DE PREVISÃO")
        print("=" * 60)
        
        y = dados[variavel_alvo].values
        
        # Preparar exógenas
        if variaveis_exogenas:
            exog = dados[variaveis_exogenas].values
            dados_multi = datos[[variavel_alvo] + variaveis_exogenas].values
        else:
            exog = None
            dados_multi = None
        
        # Criar e ajustar modelo
        self.modelo_hibrido = ModeloHibrido(
            ordem_arimax=OrdemARIMA(2, 1, 1),
            rank_vecm=1,
            ordem_garch=(1, 1)
        )
        
        resultados = self.modelo_hibrido.ajustar(
            y, exog, dados_multi,
            nomes_exog=variaveis_exogenas
        )
        
        self._dados_treino = dados
        
        print("\nModelo treinado com sucesso!")
        return resultados
    
    def prever(self, horizonte: int = None, exog_futuro: np.ndarray = None,
               gerar_cenarios: bool = True) -> ResultadoPrevisao:
        """Gera previsões."""
        if self.modelo_hibrido is None:
            raise ValueError("Modelo não treinado")
        
        horizonte = horizonte or self.config.horizonte_medio
        
        # Previsão do modelo híbrido
        resultado_hibrido = self.modelo_hibrido.prever(
            horizonte, exog_futuro, self.config.nivel_confianca
        )
        
        # Gerar datas futuras
        ultima_data = self._dados_treino.index[-1]
        datas_futuras = pd.date_range(
            start=ultima_data + pd.Timedelta(days=1),
            periods=horizonte,
            freq='B'
        )
        
        # Cenários
        cenario_otimista = None
        cenario_pessimista = None
        
        if gerar_cenarios and self.config.incluir_cenarios:
            vol_media = np.mean(resultado_hibrido.volatilidade_garch)
            cenario_otimista = resultado_hibrido.previsao - 0.5 * vol_media * resultado_hibrido.previsao
            cenario_pessimista = resultado_hibrido.previsao + 0.5 * vol_media * resultado_hibrido.previsao
        
        self.ultimo_resultado = ResultadoPrevisao(
            datas_previsao=datas_futuras.values,
            previsao_central=resultado_hibrido.previsao,
            intervalo_inferior=resultado_hibrido.intervalos[0],
            intervalo_superior=resultado_hibrido.intervalos[1],
            volatilidade_prevista=resultado_hibrido.volatilidade_garch,
            cenario_otimista=cenario_otimista,
            cenario_pessimista=cenario_pessimista,
            modelo_utilizado="ARIMAX/VECM/GARCH",
            metricas_insample=None,
            timestamp_geracao=datetime.now()
        )
        
        return self.ultimo_resultado
    
    def prever_multiplos_horizontes(self, exog_futuro: np.ndarray = None) -> Dict[str, ResultadoPrevisao]:
        """Gera previsões para múltiplos horizontes."""
        resultados = {}
        
        for nome, h in [('curto', self.config.horizonte_curto),
                        ('medio', self.config.horizonte_medio),
                        ('longo', self.config.horizonte_longo)]:
            exog_h = exog_futuro[:h] if exog_futuro is not None else None
            resultados[nome] = self.prever(h, exog_h)
        
        return resultados
    
    def gerar_relatorio(self, diretorio: Path = None) -> Dict:
        """Gera relatório completo."""
        if self.ultimo_resultado is None:
            raise ValueError("Nenhuma previsão disponível")
        
        diretorio = diretorio or Path("relatorios")
        diretorio.mkdir(parents=True, exist_ok=True)
        
        relatorio = {
            'timestamp': self.ultimo_resultado.timestamp_geracao.isoformat(),
            'modelo': self.ultimo_resultado.modelo_utilizado,
            'horizonte': len(self.ultimo_resultado.previsao_central),
            'previsao': {
                'primeiro_valor': float(self.ultimo_resultado.previsao_central[0]),
                'ultimo_valor': float(self.ultimo_resultado.previsao_central[-1]),
                'media': float(np.mean(self.ultimo_resultado.previsao_central)),
                'volatilidade_media': float(np.mean(self.ultimo_resultado.volatilidade_prevista))
            },
            'pesos_modelo': self.modelo_hibrido.pesos.__dict__ if self.modelo_hibrido else {}
        }
        
        # Salvar CSV
        df_prev = pd.DataFrame({
            'data': self.ultimo_resultado.datas_previsao,
            'previsao': self.ultimo_resultado.previsao_central,
            'ic_inferior': self.ultimo_resultado.intervalo_inferior,
            'ic_superior': self.ultimo_resultado.intervalo_superior,
            'volatilidade': self.ultimo_resultado.volatilidade_prevista
        })
        df_prev.to_csv(diretorio / 'previsao.csv', index=False)
        
        return relatorio
    
    def resumo(self) -> str:
        """Retorna resumo textual."""
        if self.ultimo_resultado is None:
            return "Nenhuma previsão disponível."
        
        r = self.ultimo_resultado
        texto = f"""
=== RESUMO DA PREVISÃO ===
Modelo: {r.modelo_utilizado}
Gerado em: {r.timestamp_geracao}
Horizonte: {len(r.previsao_central)} períodos

Previsão Central:
  - Primeiro: {r.previsao_central[0]:.4f}
  - Último: {r.previsao_central[-1]:.4f}
  - Média: {np.mean(r.previsao_central):.4f}

Volatilidade Média: {np.mean(r.volatilidade_prevista)*100:.2f}% a.a.

Intervalo de Confiança ({self.config.nivel_confianca*100:.0f}%):
  - Primeiro: [{r.intervalo_inferior[0]:.4f}, {r.intervalo_superior[0]:.4f}]
  - Último: [{r.intervalo_inferior[-1]:.4f}, {r.intervalo_superior[-1]:.4f}]
"""
        return texto

if __name__ == "__main__":
    np.random.seed(42)
    n = 500
    datas = pd.date_range("2020-01-01", periods=n, freq='B')
    
    df = pd.DataFrame({
        'ptax_media': np.random.randn(n).cumsum() + 5,
        'selic': np.random.randn(n).cumsum() + 10,
        'vix': np.abs(np.random.randn(n).cumsum()) + 20,
    }, index=datas)
    
    engine = EnginePrevisao()
    
    # Simplificado para teste
    engine._dados_treino = df
    engine.modelo_hibrido = ModeloHibrido()
    
    from dataclasses import dataclass
    
    @dataclass
    class MockPrevisao:
        previsao: np.ndarray
        previsao_arimax: np.ndarray
        previsao_vecm: np.ndarray
        volatilidade_garch: np.ndarray
        intervalos: Tuple[np.ndarray, np.ndarray]
        pesos_finais: PesosModelo
        metricas_individuais: Dict
    
    # Mock de previsão
    h = 30
    engine.modelo_hibrido.prever = lambda *args, **kwargs: MockPrevisao(
        previsao=np.full(h, 5.5),
        previsao_arimax=np.full(h, 5.4),
        previsao_vecm=np.full(h, 5.6),
        volatilidade_garch=np.full(h, 0.2),
        intervalos=(np.full(h, 5.2), np.full(h, 5.8)),
        pesos_finais=PesosModelo(0.4, 0.4, 0.2),
        metricas_individuais={}
    )
    engine.modelo_hibrido.pesos = PesosModelo(0.4, 0.4, 0.2)
    
    resultado = engine.prever(30)
    print(engine.resumo())
