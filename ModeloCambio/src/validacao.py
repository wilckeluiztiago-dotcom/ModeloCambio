#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo 03: Sistema de Validação
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026
"""

from typing import Any, Callable, Dict, List, Optional, Tuple, Union, Type
from dataclasses import dataclass
from datetime import datetime, date
import numpy as np
from functools import wraps
import re

from excecoes import (
    ErroValidacao, ErroValidacaoTipo, ErroValidacaoValor,
    ErroValidacaoTamanho, ErroValidacaoData, ErroValidacaoSerie
)

@dataclass
class ResultadoValidacao:
    """Resultado de uma operação de validação."""
    valido: bool
    mensagem: str
    campo: str
    valor_recebido: Any
    valor_esperado: Optional[str] = None

class ValidadorBase:
    """Classe base para validadores."""
    
    def __init__(self, mensagem_erro: Optional[str] = None):
        self.mensagem_erro = mensagem_erro
    
    def validar(self, valor: Any, nome_campo: str = "valor") -> ResultadoValidacao:
        raise NotImplementedError
    
    def __call__(self, valor: Any, nome_campo: str = "valor") -> ResultadoValidacao:
        return self.validar(valor, nome_campo)

class ValidadorTipo(ValidadorBase):
    """Valida se o valor é do tipo esperado."""
    
    def __init__(self, tipos_esperados: Union[Type, Tuple[Type, ...]], mensagem_erro: Optional[str] = None):
        super().__init__(mensagem_erro)
        self.tipos_esperados = tipos_esperados if isinstance(tipos_esperados, tuple) else (tipos_esperados,)
    
    def validar(self, valor: Any, nome_campo: str = "valor") -> ResultadoValidacao:
        if isinstance(valor, self.tipos_esperados):
            return ResultadoValidacao(True, "OK", nome_campo, valor)
        
        tipos_str = ", ".join(t.__name__ for t in self.tipos_esperados)
        mensagem = self.mensagem_erro or f"Esperado tipo {tipos_str}, recebido {type(valor).__name__}"
        return ResultadoValidacao(False, mensagem, nome_campo, valor, tipos_str)

class ValidadorIntervalo(ValidadorBase):
    """Valida se o valor está dentro de um intervalo."""
    
    def __init__(self, minimo: Optional[float] = None, maximo: Optional[float] = None,
                 inclusivo_min: bool = True, inclusivo_max: bool = True,
                 mensagem_erro: Optional[str] = None):
        super().__init__(mensagem_erro)
        self.minimo = minimo
        self.maximo = maximo
        self.inclusivo_min = inclusivo_min
        self.inclusivo_max = inclusivo_max
    
    def validar(self, valor: Any, nome_campo: str = "valor") -> ResultadoValidacao:
        try:
            valor_num = float(valor)
        except (TypeError, ValueError):
            return ResultadoValidacao(False, "Valor não é numérico", nome_campo, valor)
        
        if self.minimo is not None:
            if self.inclusivo_min and valor_num < self.minimo:
                return ResultadoValidacao(False, f"Valor deve ser >= {self.minimo}", nome_campo, valor)
            if not self.inclusivo_min and valor_num <= self.minimo:
                return ResultadoValidacao(False, f"Valor deve ser > {self.minimo}", nome_campo, valor)
        
        if self.maximo is not None:
            if self.inclusivo_max and valor_num > self.maximo:
                return ResultadoValidacao(False, f"Valor deve ser <= {self.maximo}", nome_campo, valor)
            if not self.inclusivo_max and valor_num >= self.maximo:
                return ResultadoValidacao(False, f"Valor deve ser < {self.maximo}", nome_campo, valor)
        
        return ResultadoValidacao(True, "OK", nome_campo, valor)

class ValidadorTamanho(ValidadorBase):
    """Valida o tamanho de sequências."""
    
    def __init__(self, tamanho_minimo: Optional[int] = None, tamanho_maximo: Optional[int] = None,
                 tamanho_exato: Optional[int] = None, mensagem_erro: Optional[str] = None):
        super().__init__(mensagem_erro)
        self.tamanho_minimo = tamanho_minimo
        self.tamanho_maximo = tamanho_maximo
        self.tamanho_exato = tamanho_exato
    
    def validar(self, valor: Any, nome_campo: str = "valor") -> ResultadoValidacao:
        try:
            tamanho = len(valor)
        except TypeError:
            return ResultadoValidacao(False, "Valor não tem tamanho", nome_campo, valor)
        
        if self.tamanho_exato is not None and tamanho != self.tamanho_exato:
            return ResultadoValidacao(False, f"Tamanho deve ser exatamente {self.tamanho_exato}", nome_campo, valor)
        
        if self.tamanho_minimo is not None and tamanho < self.tamanho_minimo:
            return ResultadoValidacao(False, f"Tamanho mínimo é {self.tamanho_minimo}", nome_campo, valor)
        
        if self.tamanho_maximo is not None and tamanho > self.tamanho_maximo:
            return ResultadoValidacao(False, f"Tamanho máximo é {self.tamanho_maximo}", nome_campo, valor)
        
        return ResultadoValidacao(True, "OK", nome_campo, valor)

class ValidadorData(ValidadorBase):
    """Valida datas."""
    
    def __init__(self, data_minima: Optional[datetime] = None, data_maxima: Optional[datetime] = None,
                 formato: str = "%Y-%m-%d", mensagem_erro: Optional[str] = None):
        super().__init__(mensagem_erro)
        self.data_minima = data_minima
        self.data_maxima = data_maxima
        self.formato = formato
    
    def validar(self, valor: Any, nome_campo: str = "valor") -> ResultadoValidacao:
        if isinstance(valor, str):
            try:
                valor = datetime.strptime(valor, self.formato)
            except ValueError:
                return ResultadoValidacao(False, f"Formato de data inválido (esperado: {self.formato})", nome_campo, valor)
        
        if not isinstance(valor, (datetime, date)):
            return ResultadoValidacao(False, "Valor não é uma data válida", nome_campo, valor)
        
        if self.data_minima and valor < self.data_minima:
            return ResultadoValidacao(False, f"Data deve ser após {self.data_minima}", nome_campo, valor)
        
        if self.data_maxima and valor > self.data_maxima:
            return ResultadoValidacao(False, f"Data deve ser antes de {self.data_maxima}", nome_campo, valor)
        
        return ResultadoValidacao(True, "OK", nome_campo, valor)

class ValidadorArray(ValidadorBase):
    """Valida arrays numpy."""
    
    def __init__(self, dimensoes: Optional[int] = None, dtype: Optional[Type] = None,
                 permitir_nan: bool = False, permitir_inf: bool = False,
                 mensagem_erro: Optional[str] = None):
        super().__init__(mensagem_erro)
        self.dimensoes = dimensoes
        self.dtype = dtype
        self.permitir_nan = permitir_nan
        self.permitir_inf = permitir_inf
    
    def validar(self, valor: Any, nome_campo: str = "valor") -> ResultadoValidacao:
        if not isinstance(valor, np.ndarray):
            return ResultadoValidacao(False, "Valor não é um array numpy", nome_campo, valor)
        
        if self.dimensoes is not None and valor.ndim != self.dimensoes:
            return ResultadoValidacao(False, f"Array deve ter {self.dimensoes} dimensões", nome_campo, valor)
        
        if self.dtype is not None and not np.issubdtype(valor.dtype, self.dtype):
            return ResultadoValidacao(False, f"Array dtype deve ser {self.dtype}", nome_campo, valor)
        
        if not self.permitir_nan and np.any(np.isnan(valor)):
            return ResultadoValidacao(False, "Array não pode conter NaN", nome_campo, valor)
        
        if not self.permitir_inf and np.any(np.isinf(valor)):
            return ResultadoValidacao(False, "Array não pode conter Inf", nome_campo, valor)
        
        return ResultadoValidacao(True, "OK", nome_campo, valor)

class ValidadorSerieTemporal(ValidadorBase):
    """Valida séries temporais."""
    
    def __init__(self, tamanho_minimo: int = 30, permitir_nan: bool = True,
                 max_nan_proporcao: float = 0.1, mensagem_erro: Optional[str] = None):
        super().__init__(mensagem_erro)
        self.tamanho_minimo = tamanho_minimo
        self.permitir_nan = permitir_nan
        self.max_nan_proporcao = max_nan_proporcao
    
    def validar(self, valor: Any, nome_campo: str = "valor") -> ResultadoValidacao:
        if not hasattr(valor, '__len__'):
            return ResultadoValidacao(False, "Série não tem tamanho", nome_campo, valor)
        
        tamanho = len(valor)
        if tamanho < self.tamanho_minimo:
            return ResultadoValidacao(False, f"Série muito curta (mín: {self.tamanho_minimo})", nome_campo, valor)
        
        arr = np.asarray(valor)
        nan_count = np.sum(np.isnan(arr))
        
        if not self.permitir_nan and nan_count > 0:
            return ResultadoValidacao(False, "Série não pode conter NaN", nome_campo, valor)
        
        if nan_count / tamanho > self.max_nan_proporcao:
            return ResultadoValidacao(False, f"Muitos NaN ({nan_count}/{tamanho})", nome_campo, valor)
        
        return ResultadoValidacao(True, "OK", nome_campo, valor)

class ValidadorComposto(ValidadorBase):
    """Combina múltiplos validadores."""
    
    def __init__(self, validadores: List[ValidadorBase], modo: str = "todos"):
        super().__init__()
        self.validadores = validadores
        self.modo = modo  # "todos" ou "qualquer"
    
    def validar(self, valor: Any, nome_campo: str = "valor") -> ResultadoValidacao:
        resultados = [v.validar(valor, nome_campo) for v in self.validadores]
        
        if self.modo == "todos":
            for r in resultados:
                if not r.valido:
                    return r
            return ResultadoValidacao(True, "OK", nome_campo, valor)
        else:
            for r in resultados:
                if r.valido:
                    return r
            return ResultadoValidacao(False, "Nenhuma validação passou", nome_campo, valor)

def validar_parametros(**validadores: ValidadorBase):
    """Decorador para validar parâmetros de função."""
    def decorador(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            import inspect
            sig = inspect.signature(func)
            params = list(sig.parameters.keys())
            
            todos_args = dict(zip(params, args))
            todos_args.update(kwargs)
            
            for nome_param, validador in validadores.items():
                if nome_param in todos_args:
                    resultado = validador.validar(todos_args[nome_param], nome_param)
                    if not resultado.valido:
                        raise ErroValidacao(resultado.mensagem, nome_param, todos_args[nome_param])
            
            return func(*args, **kwargs)
        return wrapper
    return decorador

def validar_serie_temporal(serie: np.ndarray, nome: str = "serie", tamanho_minimo: int = 30,
                          permitir_nan: bool = True, max_nan: float = 0.1) -> None:
    """Função utilitária para validar séries temporais."""
    validador = ValidadorSerieTemporal(tamanho_minimo, permitir_nan, max_nan)
    resultado = validador.validar(serie, nome)
    if not resultado.valido:
        raise ErroValidacaoSerie(resultado.mensagem, nome)

def validar_intervalo_datas(data_inicio: datetime, data_fim: datetime) -> None:
    """Valida que data_inicio é anterior a data_fim."""
    if data_inicio >= data_fim:
        raise ErroValidacaoData("Data início deve ser anterior à data fim", "intervalo_datas")

def validar_ordem_arima(p: int, d: int, q: int) -> None:
    """Valida ordem ARIMA."""
    validador_nao_negativo = ValidadorIntervalo(minimo=0)
    for valor, nome in [(p, "p"), (d, "d"), (q, "q")]:
        resultado = validador_nao_negativo.validar(valor, nome)
        if not resultado.valido:
            raise ErroValidacaoValor(resultado.mensagem, nome, valor)

def validar_nivel_confianca(nivel: float) -> None:
    """Valida nível de confiança (0 < nivel < 1)."""
    validador = ValidadorIntervalo(minimo=0, maximo=1, inclusivo_min=False, inclusivo_max=False)
    resultado = validador.validar(nivel, "nivel_confianca")
    if not resultado.valido:
        raise ErroValidacaoValor(resultado.mensagem, "nivel_confianca", nivel)

def validar_matriz_covariancia(matriz: np.ndarray) -> None:
    """Valida se matriz é de covariância válida (simétrica e semi-definida positiva)."""
    if matriz.ndim != 2 or matriz.shape[0] != matriz.shape[1]:
        raise ErroValidacao("Matriz deve ser quadrada", "matriz_covariancia", matriz.shape)
    
    if not np.allclose(matriz, matriz.T):
        raise ErroValidacao("Matriz deve ser simétrica", "matriz_covariancia", None)
    
    autovalores = np.linalg.eigvalsh(matriz)
    if np.any(autovalores < -1e-10):
        raise ErroValidacao("Matriz deve ser semi-definida positiva", "matriz_covariancia", autovalores.min())

if __name__ == "__main__":
    print("Testando validadores...")
    
    validador_int = ValidadorTipo(int)
    print(validador_int.validar(42, "teste"))
    print(validador_int.validar("texto", "teste"))
    
    validador_range = ValidadorIntervalo(minimo=0, maximo=100)
    print(validador_range.validar(50, "valor"))
    print(validador_range.validar(150, "valor"))
    
    arr = np.random.randn(100)
    validador_serie = ValidadorSerieTemporal(tamanho_minimo=50)
    print(validador_serie.validar(arr, "serie"))
