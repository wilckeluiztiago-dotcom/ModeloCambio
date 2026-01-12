#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo __init__: Inicialização do Pacote
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026
"""

__version__ = "1.0.0"
__author__ = "Luiz Tiago Wilcke"

from .configuracao import CONFIGURACAO
from .tipos_dados import SerieTemporalDTO, ResultadoPrevisaoDTO
from .excecoes import ModeloCambioError
