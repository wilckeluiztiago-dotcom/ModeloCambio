#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo 04: Sistema de Exceções Customizadas
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026
"""

from typing import Any, Optional, Dict, List
from datetime import datetime
import traceback
import json

class ErroModeloCambio(Exception):
    """Exceção base para todos os erros do sistema."""
    
    def __init__(self, mensagem: str, codigo: str = "ERRO_GENERICO", detalhes: Optional[Dict[str, Any]] = None):
        super().__init__(mensagem)
        self.mensagem = mensagem
        self.codigo = codigo
        self.detalhes = detalhes or {}
        self.timestamp = datetime.now()
        self.stack_trace = traceback.format_exc()
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "codigo": self.codigo,
            "mensagem": self.mensagem,
            "detalhes": self.detalhes,
            "timestamp": self.timestamp.isoformat(),
            "tipo": self.__class__.__name__
        }
    
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)
    
    def __str__(self) -> str:
        return f"[{self.codigo}] {self.mensagem}"

# Erros de Validação
class ErroValidacao(ErroModeloCambio):
    """Erro de validação de dados ou parâmetros."""
    
    def __init__(self, mensagem: str, campo: str, valor_recebido: Any = None):
        super().__init__(mensagem, "ERRO_VALIDACAO", {"campo": campo, "valor_recebido": str(valor_recebido)})
        self.campo = campo
        self.valor_recebido = valor_recebido

class ErroValidacaoTipo(ErroValidacao):
    """Erro quando tipo do valor é inválido."""
    
    def __init__(self, campo: str, tipo_esperado: str, tipo_recebido: str):
        mensagem = f"Campo '{campo}': esperado tipo {tipo_esperado}, recebido {tipo_recebido}"
        super().__init__(mensagem, campo)
        self.codigo = "ERRO_VALIDACAO_TIPO"
        self.detalhes.update({"tipo_esperado": tipo_esperado, "tipo_recebido": tipo_recebido})

class ErroValidacaoValor(ErroValidacao):
    """Erro quando valor está fora do range válido."""
    
    def __init__(self, mensagem: str, campo: str, valor: Any):
        super().__init__(mensagem, campo, valor)
        self.codigo = "ERRO_VALIDACAO_VALOR"

class ErroValidacaoTamanho(ErroValidacao):
    """Erro de tamanho de coleção."""
    
    def __init__(self, campo: str, tamanho_esperado: int, tamanho_recebido: int):
        mensagem = f"Campo '{campo}': esperado tamanho {tamanho_esperado}, recebido {tamanho_recebido}"
        super().__init__(mensagem, campo)
        self.codigo = "ERRO_VALIDACAO_TAMANHO"
        self.detalhes.update({"tamanho_esperado": tamanho_esperado, "tamanho_recebido": tamanho_recebido})

class ErroValidacaoData(ErroValidacao):
    """Erro de data inválida."""
    
    def __init__(self, mensagem: str, campo: str):
        super().__init__(mensagem, campo)
        self.codigo = "ERRO_VALIDACAO_DATA"

class ErroValidacaoSerie(ErroValidacao):
    """Erro de série temporal inválida."""
    
    def __init__(self, mensagem: str, nome_serie: str):
        super().__init__(mensagem, nome_serie)
        self.codigo = "ERRO_VALIDACAO_SERIE"

# Erros de Dados
class ErroDados(ErroModeloCambio):
    """Erro relacionado a dados."""
    
    def __init__(self, mensagem: str, codigo: str = "ERRO_DADOS", detalhes: Optional[Dict[str, Any]] = None):
        super().__init__(mensagem, codigo, detalhes)

class ErroColetaDados(ErroDados):
    """Erro durante coleta de dados de APIs."""
    
    def __init__(self, fonte: str, mensagem: str, url: Optional[str] = None, status_code: Optional[int] = None):
        super().__init__(mensagem, "ERRO_COLETA_DADOS", {"fonte": fonte, "url": url, "status_code": status_code})
        self.fonte = fonte
        self.url = url
        self.status_code = status_code

class ErroDadosFaltantes(ErroDados):
    """Erro quando há dados faltantes críticos."""
    
    def __init__(self, variavel: str, percentual_faltante: float, limite: float):
        mensagem = f"Variável '{variavel}' tem {percentual_faltante:.1%} de dados faltantes (limite: {limite:.1%})"
        super().__init__(mensagem, "ERRO_DADOS_FALTANTES", {"variavel": variavel, "percentual": percentual_faltante})

class ErroDadosInsuficientes(ErroDados):
    """Erro quando não há dados suficientes."""
    
    def __init__(self, tamanho_atual: int, tamanho_minimo: int, contexto: str = ""):
        mensagem = f"Dados insuficientes: {tamanho_atual} observações (mínimo: {tamanho_minimo})"
        if contexto:
            mensagem += f" - {contexto}"
        super().__init__(mensagem, "ERRO_DADOS_INSUFICIENTES", {"tamanho_atual": tamanho_atual, "tamanho_minimo": tamanho_minimo})

class ErroAlinhamentoDados(ErroDados):
    """Erro quando séries temporais não estão alinhadas."""
    
    def __init__(self, series: List[str], tamanhos: List[int]):
        mensagem = f"Séries com tamanhos diferentes: {dict(zip(series, tamanhos))}"
        super().__init__(mensagem, "ERRO_ALINHAMENTO_DADOS", {"series": series, "tamanhos": tamanhos})

# Erros de Modelo
class ErroModelo(ErroModeloCambio):
    """Erro relacionado a modelos estatísticos."""
    
    def __init__(self, modelo: str, mensagem: str, detalhes: Optional[Dict[str, Any]] = None):
        super().__init__(mensagem, "ERRO_MODELO", {"modelo": modelo, **(detalhes or {})})
        self.modelo = modelo

class ErroConvergencia(ErroModelo):
    """Erro quando modelo não converge."""
    
    def __init__(self, modelo: str, iteracoes: int, tolerancia: float):
        mensagem = f"Modelo {modelo} não convergiu após {iteracoes} iterações (tol: {tolerancia})"
        super().__init__(modelo, mensagem, {"iteracoes": iteracoes, "tolerancia": tolerancia})
        self.codigo = "ERRO_CONVERGENCIA"

class ErroEstimacao(ErroModelo):
    """Erro durante estimação de parâmetros."""
    
    def __init__(self, modelo: str, parametro: str, motivo: str):
        mensagem = f"Erro ao estimar '{parametro}' em {modelo}: {motivo}"
        super().__init__(modelo, mensagem, {"parametro": parametro, "motivo": motivo})
        self.codigo = "ERRO_ESTIMACAO"

class ErroMatrizSingular(ErroModelo):
    """Erro de matriz singular."""
    
    def __init__(self, modelo: str, operacao: str):
        mensagem = f"Matriz singular encontrada em {modelo} durante {operacao}"
        super().__init__(modelo, mensagem, {"operacao": operacao})
        self.codigo = "ERRO_MATRIZ_SINGULAR"

class ErroEstacionariedade(ErroModelo):
    """Erro relacionado a estacionariedade."""
    
    def __init__(self, serie: str, teste: str, p_valor: float):
        mensagem = f"Série '{serie}' não é estacionária (teste {teste}, p-valor: {p_valor:.4f})"
        super().__init__("teste_estacionariedade", mensagem, {"serie": serie, "teste": teste, "p_valor": p_valor})
        self.codigo = "ERRO_ESTACIONARIEDADE"

class ErroCointegracao(ErroModelo):
    """Erro relacionado a cointegração."""
    
    def __init__(self, mensagem: str, rank_encontrado: int, rank_esperado: int):
        super().__init__("teste_cointegracao", mensagem, {"rank_encontrado": rank_encontrado, "rank_esperado": rank_esperado})
        self.codigo = "ERRO_COINTEGRACAO"

class ErroOrdemModelo(ErroModelo):
    """Erro de ordem de modelo inválida."""
    
    def __init__(self, modelo: str, parametro: str, valor: int, limite: int):
        mensagem = f"Ordem {parametro}={valor} inválida para {modelo} (limite: {limite})"
        super().__init__(modelo, mensagem, {"parametro": parametro, "valor": valor, "limite": limite})
        self.codigo = "ERRO_ORDEM_MODELO"

# Erros de Previsão
class ErroPrevisao(ErroModeloCambio):
    """Erro durante geração de previsões."""
    
    def __init__(self, mensagem: str, modelo: str, horizonte: int):
        super().__init__(mensagem, "ERRO_PREVISAO", {"modelo": modelo, "horizonte": horizonte})

class ErroHorizonteInvalido(ErroPrevisao):
    """Erro de horizonte de previsão inválido."""
    
    def __init__(self, horizonte: int, maximo: int):
        mensagem = f"Horizonte {horizonte} excede máximo permitido ({maximo})"
        super().__init__(mensagem, "geral", horizonte)
        self.codigo = "ERRO_HORIZONTE_INVALIDO"

# Erros de Sistema
class ErroSistema(ErroModeloCambio):
    """Erro de sistema/infraestrutura."""
    
    def __init__(self, mensagem: str, componente: str):
        super().__init__(mensagem, "ERRO_SISTEMA", {"componente": componente})

class ErroCache(ErroSistema):
    """Erro de operação de cache."""
    
    def __init__(self, operacao: str, chave: str, motivo: str):
        mensagem = f"Erro de cache ({operacao}) para chave '{chave}': {motivo}"
        super().__init__(mensagem, "cache")
        self.codigo = "ERRO_CACHE"

class ErroPersistencia(ErroSistema):
    """Erro de persistência de dados."""
    
    def __init__(self, operacao: str, caminho: str, motivo: str):
        mensagem = f"Erro de persistência ({operacao}) em '{caminho}': {motivo}"
        super().__init__(mensagem, "persistencia")
        self.codigo = "ERRO_PERSISTENCIA"

class ErroConfiguracao(ErroSistema):
    """Erro de configuração."""
    
    def __init__(self, parametro: str, valor: Any, motivo: str):
        mensagem = f"Configuração inválida '{parametro}={valor}': {motivo}"
        super().__init__(mensagem, "configuracao")
        self.codigo = "ERRO_CONFIGURACAO"

# Erros de Rede Neural
class ErroRedeNeural(ErroModelo):
    """Erro específico de redes neurais."""
    
    def __init__(self, arquitetura: str, mensagem: str, detalhes: Optional[Dict[str, Any]] = None):
        super().__init__(arquitetura, mensagem, detalhes)
        self.codigo = "ERRO_REDE_NEURAL"

class ErroTreinamento(ErroRedeNeural):
    """Erro durante treinamento."""
    
    def __init__(self, arquitetura: str, epoca: int, loss: float, motivo: str):
        mensagem = f"Erro no treinamento na época {epoca} (loss: {loss}): {motivo}"
        super().__init__(arquitetura, mensagem, {"epoca": epoca, "loss": loss})
        self.codigo = "ERRO_TREINAMENTO"

class GerenciadorExcecoes:
    """Gerenciador centralizado de exceções."""
    
    def __init__(self, logger=None):
        self.logger = logger
        self.historico_erros: List[ErroModeloCambio] = []
    
    def registrar(self, erro: ErroModeloCambio) -> None:
        self.historico_erros.append(erro)
        if self.logger:
            self.logger.error(str(erro), extra=erro.to_dict())
    
    def obter_historico(self, codigo: Optional[str] = None) -> List[ErroModeloCambio]:
        if codigo:
            return [e for e in self.historico_erros if e.codigo == codigo]
        return self.historico_erros
    
    def limpar_historico(self) -> None:
        self.historico_erros.clear()
    
    def resumo(self) -> Dict[str, int]:
        resumo = {}
        for erro in self.historico_erros:
            resumo[erro.codigo] = resumo.get(erro.codigo, 0) + 1
        return resumo

if __name__ == "__main__":
    print("Testando sistema de exceções...")
    
    try:
        raise ErroColetaDados("BCB", "Timeout na requisição", "https://api.bcb.gov.br", 504)
    except ErroModeloCambio as e:
        print(e)
        print(e.to_json())
    
    try:
        raise ErroConvergencia("ARIMA(2,1,2)", 500, 1e-8)
    except ErroModelo as e:
        print(e)
