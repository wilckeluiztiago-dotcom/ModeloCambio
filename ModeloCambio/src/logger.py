#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo 05: Sistema de Logging Avançado
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026
"""

import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, Union
from dataclasses import dataclass, field
from logging.handlers import RotatingFileHandler, TimedRotatingFileHandler
import json
import traceback
from functools import wraps
import time
from contextlib import contextmanager

@dataclass
class ConfiguracaoLogger:
    """Configuração do sistema de logging."""
    nivel: int = logging.INFO
    formato: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    formato_data: str = "%Y-%m-%d %H:%M:%S"
    diretorio_logs: Path = field(default_factory=lambda: Path("logs"))
    arquivo_principal: str = "modelo_cambio.log"
    arquivo_erros: str = "erros.log"
    arquivo_performance: str = "performance.log"
    max_bytes: int = 10 * 1024 * 1024  # 10 MB
    backup_count: int = 5
    console_habilitado: bool = True
    arquivo_habilitado: bool = True
    json_format: bool = False

class FormatterJSON(logging.Formatter):
    """Formatter que produz logs em formato JSON."""
    
    def format(self, record: logging.LogRecord) -> str:
        log_dict = {
            "timestamp": datetime.fromtimestamp(record.created).isoformat(),
            "nivel": record.levelname,
            "logger": record.name,
            "mensagem": record.getMessage(),
            "modulo": record.module,
            "funcao": record.funcName,
            "linha": record.lineno
        }
        if hasattr(record, 'extra_data'):
            log_dict["extra"] = record.extra_data
        if record.exc_info:
            log_dict["excecao"] = self.formatException(record.exc_info)
        return json.dumps(log_dict, ensure_ascii=False)

class FiltroNivel(logging.Filter):
    """Filtra logs por nível."""
    
    def __init__(self, nivel_minimo: int, nivel_maximo: int = logging.CRITICAL):
        super().__init__()
        self.nivel_minimo = nivel_minimo
        self.nivel_maximo = nivel_maximo
    
    def filter(self, record: logging.LogRecord) -> bool:
        return self.nivel_minimo <= record.levelno <= self.nivel_maximo

class LoggerModelo:
    """Logger customizado para o modelo de câmbio."""
    
    _instancia: Optional['LoggerModelo'] = None
    
    def __new__(cls, config: Optional[ConfiguracaoLogger] = None) -> 'LoggerModelo':
        if cls._instancia is None:
            cls._instancia = super().__new__(cls)
            cls._instancia._inicializado = False
        return cls._instancia
    
    def __init__(self, config: Optional[ConfiguracaoLogger] = None):
        if self._inicializado:
            return
        self.config = config or ConfiguracaoLogger()
        self._configurar_logging()
        self._inicializado = True
    
    def _configurar_logging(self) -> None:
        """Configura o sistema de logging."""
        self.config.diretorio_logs.mkdir(parents=True, exist_ok=True)
        
        self.logger_raiz = logging.getLogger("ModeloCambio")
        self.logger_raiz.setLevel(self.config.nivel)
        self.logger_raiz.handlers.clear()
        
        if self.config.json_format:
            formatter = FormatterJSON()
        else:
            formatter = logging.Formatter(self.config.formato, self.config.formato_data)
        
        if self.config.console_habilitado:
            handler_console = logging.StreamHandler(sys.stdout)
            handler_console.setLevel(self.config.nivel)
            handler_console.setFormatter(formatter)
            self.logger_raiz.addHandler(handler_console)
        
        if self.config.arquivo_habilitado:
            caminho_principal = self.config.diretorio_logs / self.config.arquivo_principal
            handler_arquivo = RotatingFileHandler(
                caminho_principal,
                maxBytes=self.config.max_bytes,
                backupCount=self.config.backup_count,
                encoding='utf-8'
            )
            handler_arquivo.setLevel(self.config.nivel)
            handler_arquivo.setFormatter(formatter)
            self.logger_raiz.addHandler(handler_arquivo)
            
            caminho_erros = self.config.diretorio_logs / self.config.arquivo_erros
            handler_erros = RotatingFileHandler(
                caminho_erros,
                maxBytes=self.config.max_bytes,
                backupCount=self.config.backup_count,
                encoding='utf-8'
            )
            handler_erros.setLevel(logging.ERROR)
            handler_erros.setFormatter(formatter)
            self.logger_raiz.addHandler(handler_erros)
        
        self.logger_performance = logging.getLogger("ModeloCambio.Performance")
        if self.config.arquivo_habilitado:
            caminho_perf = self.config.diretorio_logs / self.config.arquivo_performance
            handler_perf = RotatingFileHandler(
                caminho_perf,
                maxBytes=self.config.max_bytes,
                backupCount=self.config.backup_count,
                encoding='utf-8'
            )
            handler_perf.setFormatter(formatter)
            self.logger_performance.addHandler(handler_perf)
    
    def obter_logger(self, nome: str) -> logging.Logger:
        """Obtém um logger com nome específico."""
        return logging.getLogger(f"ModeloCambio.{nome}")
    
    def debug(self, mensagem: str, **kwargs) -> None:
        self.logger_raiz.debug(mensagem, extra={'extra_data': kwargs} if kwargs else None)
    
    def info(self, mensagem: str, **kwargs) -> None:
        self.logger_raiz.info(mensagem, extra={'extra_data': kwargs} if kwargs else None)
    
    def warning(self, mensagem: str, **kwargs) -> None:
        self.logger_raiz.warning(mensagem, extra={'extra_data': kwargs} if kwargs else None)
    
    def error(self, mensagem: str, exc_info: bool = False, **kwargs) -> None:
        self.logger_raiz.error(mensagem, exc_info=exc_info, extra={'extra_data': kwargs} if kwargs else None)
    
    def critical(self, mensagem: str, exc_info: bool = True, **kwargs) -> None:
        self.logger_raiz.critical(mensagem, exc_info=exc_info, extra={'extra_data': kwargs} if kwargs else None)
    
    def log_metricas(self, metricas: Dict[str, float], contexto: str = "") -> None:
        """Loga métricas de modelo."""
        msg = f"Métricas {contexto}: " + ", ".join(f"{k}={v:.6f}" for k, v in metricas.items())
        self.logger_raiz.info(msg)
    
    def log_performance(self, operacao: str, duracao_segundos: float, **detalhes) -> None:
        """Loga informações de performance."""
        msg = f"[PERF] {operacao}: {duracao_segundos:.4f}s"
        if detalhes:
            msg += " | " + ", ".join(f"{k}={v}" for k, v in detalhes.items())
        self.logger_performance.info(msg)

@contextmanager
def medir_tempo(logger: LoggerModelo, operacao: str, **detalhes):
    """Context manager para medir tempo de execução."""
    inicio = time.perf_counter()
    try:
        yield
    finally:
        duracao = time.perf_counter() - inicio
        logger.log_performance(operacao, duracao, **detalhes)

def log_execucao(operacao: str = None, nivel: int = logging.DEBUG):
    """Decorador para logar execução de funções."""
    def decorador(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            nome_operacao = operacao or func.__name__
            logger = obter_logger_global()
            logger.debug(f"Iniciando {nome_operacao}")
            inicio = time.perf_counter()
            try:
                resultado = func(*args, **kwargs)
                duracao = time.perf_counter() - inicio
                logger.debug(f"Concluído {nome_operacao} em {duracao:.4f}s")
                return resultado
            except Exception as e:
                duracao = time.perf_counter() - inicio
                logger.error(f"Erro em {nome_operacao} após {duracao:.4f}s: {e}", exc_info=True)
                raise
        return wrapper
    return decorador

def obter_logger_global() -> LoggerModelo:
    """Obtém a instância global do logger."""
    return LoggerModelo()

def configurar_logger(nivel: Union[int, str] = logging.INFO, 
                      diretorio: Optional[Path] = None,
                      json_format: bool = False) -> LoggerModelo:
    """Configura e retorna o logger global."""
    if isinstance(nivel, str):
        nivel = getattr(logging, nivel.upper(), logging.INFO)
    
    config = ConfiguracaoLogger(
        nivel=nivel,
        diretorio_logs=diretorio or Path("logs"),
        json_format=json_format
    )
    LoggerModelo._instancia = None
    return LoggerModelo(config)

class LoggerContexto:
    """Logger com contexto adicional."""
    
    def __init__(self, logger: LoggerModelo, contexto: Dict[str, Any]):
        self.logger = logger
        self.contexto = contexto
    
    def _adicionar_contexto(self, kwargs: Dict) -> Dict:
        return {**self.contexto, **kwargs}
    
    def info(self, mensagem: str, **kwargs) -> None:
        self.logger.info(mensagem, **self._adicionar_contexto(kwargs))
    
    def debug(self, mensagem: str, **kwargs) -> None:
        self.logger.debug(mensagem, **self._adicionar_contexto(kwargs))
    
    def error(self, mensagem: str, **kwargs) -> None:
        self.logger.error(mensagem, **self._adicionar_contexto(kwargs))

def criar_logger_modelo(nome_modelo: str) -> LoggerContexto:
    """Cria um logger com contexto de modelo."""
    return LoggerContexto(obter_logger_global(), {"modelo": nome_modelo})

if __name__ == "__main__":
    logger = configurar_logger(nivel=logging.DEBUG)
    
    logger.info("Sistema iniciado")
    logger.debug("Carregando configurações", arquivo="config.json")
    logger.warning("Taxa de câmbio volátil detectada")
    
    with medir_tempo(logger, "processamento_dados", registros=1000):
        time.sleep(0.1)
    
    @log_execucao("calculo_modelo")
    def calcular_modelo():
        time.sleep(0.05)
        return 42
    
    resultado = calcular_modelo()
    logger.info(f"Resultado: {resultado}")
    
    logger.log_metricas({"rmse": 0.0234, "mae": 0.0156, "mape": 1.23}, "ARIMA")
