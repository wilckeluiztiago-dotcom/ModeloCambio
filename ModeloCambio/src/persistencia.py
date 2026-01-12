#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo 14: Persistência de Dados
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, asdict
from datetime import datetime
import json
import pickle
import gzip
import hashlib
from abc import ABC, abstractmethod

@dataclass
class MetadadosPersistencia:
    """Metadados de um arquivo persistido."""
    nome: str
    tipo: str
    data_criacao: str
    tamanho_bytes: int
    hash_conteudo: str
    versao: str = "1.0"
    descricao: str = ""
    
    def to_dict(self) -> Dict:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, dados: Dict) -> 'MetadadosPersistencia':
        return cls(**dados)

class SerializadorBase(ABC):
    """Classe abstrata para serializadores."""
    
    @abstractmethod
    def salvar(self, dados: Any, caminho: Path) -> None:
        pass
    
    @abstractmethod
    def carregar(self, caminho: Path) -> Any:
        pass
    
    @property
    @abstractmethod
    def extensao(self) -> str:
        pass

class SerializadorParquet(SerializadorBase):
    """Serialização Parquet para DataFrames."""
    
    @property
    def extensao(self) -> str:
        return ".parquet"
    
    def salvar(self, dados: pd.DataFrame, caminho: Path) -> None:
        dados.to_parquet(caminho, compression='snappy')
    
    def carregar(self, caminho: Path) -> pd.DataFrame:
        return pd.read_parquet(caminho)

class SerializadorCSV(SerializadorBase):
    """Serialização CSV."""
    
    @property
    def extensao(self) -> str:
        return ".csv"
    
    def salvar(self, dados: pd.DataFrame, caminho: Path) -> None:
        dados.to_csv(caminho, index=True)
    
    def carregar(self, caminho: Path) -> pd.DataFrame:
        df = pd.read_csv(caminho, index_col=0, parse_dates=True)
        return df

class SerializadorPickle(SerializadorBase):
    """Serialização Pickle comprimido."""
    
    def __init__(self, comprimir: bool = True):
        self.comprimir = comprimir
    
    @property
    def extensao(self) -> str:
        return ".pkl.gz" if self.comprimir else ".pkl"
    
    def salvar(self, dados: Any, caminho: Path) -> None:
        if self.comprimir:
            with gzip.open(caminho, 'wb') as f:
                pickle.dump(dados, f, protocol=pickle.HIGHEST_PROTOCOL)
        else:
            with open(caminho, 'wb') as f:
                pickle.dump(dados, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    def carregar(self, caminho: Path) -> Any:
        if self.comprimir or str(caminho).endswith('.gz'):
            with gzip.open(caminho, 'rb') as f:
                return pickle.load(f)
        else:
            with open(caminho, 'rb') as f:
                return pickle.load(f)

class SerializadorJSON(SerializadorBase):
    """Serialização JSON."""
    
    @property
    def extensao(self) -> str:
        return ".json"
    
    def salvar(self, dados: Dict, caminho: Path) -> None:
        with open(caminho, 'w', encoding='utf-8') as f:
            json.dump(dados, f, indent=2, ensure_ascii=False, default=str)
    
    def carregar(self, caminho: Path) -> Dict:
        with open(caminho, 'r', encoding='utf-8') as f:
            return json.load(f)

class SerializadorNumpy(SerializadorBase):
    """Serialização de arrays NumPy."""
    
    def __init__(self, comprimir: bool = True):
        self.comprimir = comprimir
    
    @property
    def extensao(self) -> str:
        return ".npz" if self.comprimir else ".npy"
    
    def salvar(self, dados: Union[np.ndarray, Dict[str, np.ndarray]], caminho: Path) -> None:
        if isinstance(dados, dict):
            if self.comprimir:
                np.savez_compressed(caminho, **dados)
            else:
                np.savez(caminho, **dados)
        else:
            if self.comprimir:
                np.savez_compressed(caminho, data=dados)
            else:
                np.save(caminho, dados)
    
    def carregar(self, caminho: Path) -> Union[np.ndarray, Dict[str, np.ndarray]]:
        if str(caminho).endswith('.npz'):
            loaded = np.load(caminho)
            if list(loaded.keys()) == ['data']:
                return loaded['data']
            return dict(loaded)
        else:
            return np.load(caminho)

class GerenciadorPersistencia:
    """Gerenciador de persistência de dados."""
    
    SERIALIZADORES = {
        'parquet': SerializadorParquet(),
        'csv': SerializadorCSV(),
        'pickle': SerializadorPickle(comprimir=True),
        'json': SerializadorJSON(),
        'numpy': SerializadorNumpy(comprimir=True),
    }
    
    def __init__(self, diretorio_base: Path):
        self.diretorio_base = Path(diretorio_base)
        self.diretorio_base.mkdir(parents=True, exist_ok=True)
        self.diretorio_modelos = self.diretorio_base / "modelos"
        self.diretorio_dados = self.diretorio_base / "dados"
        self.diretorio_resultados = self.diretorio_base / "resultados"
        
        for diretorio in [self.diretorio_modelos, self.diretorio_dados, self.diretorio_resultados]:
            diretorio.mkdir(exist_ok=True)
        
        self.indice: Dict[str, MetadadosPersistencia] = {}
        self._carregar_indice()
    
    def _caminho_indice(self) -> Path:
        return self.diretorio_base / "_indice.json"
    
    def _carregar_indice(self) -> None:
        caminho = self._caminho_indice()
        if caminho.exists():
            with open(caminho, 'r') as f:
                dados = json.load(f)
            self.indice = {k: MetadadosPersistencia.from_dict(v) for k, v in dados.items()}
    
    def _salvar_indice(self) -> None:
        with open(self._caminho_indice(), 'w') as f:
            dados = {k: v.to_dict() for k, v in self.indice.items()}
            json.dump(dados, f, indent=2)
    
    def _calcular_hash(self, dados: Any) -> str:
        return hashlib.md5(pickle.dumps(dados)).hexdigest()[:16]
    
    def salvar(self, dados: Any, nome: str, tipo: str = 'parquet',
               subdiretorio: str = 'dados', descricao: str = "") -> Path:
        """Salva dados com metadados."""
        serializador = self.SERIALIZADORES.get(tipo)
        if serializador is None:
            raise ValueError(f"Tipo desconhecido: {tipo}")
        
        diretorio = self.diretorio_base / subdiretorio
        diretorio.mkdir(exist_ok=True)
        
        caminho = diretorio / f"{nome}{serializador.extensao}"
        serializador.salvar(dados, caminho)
        
        metadados = MetadadosPersistencia(
            nome=nome,
            tipo=tipo,
            data_criacao=datetime.now().isoformat(),
            tamanho_bytes=caminho.stat().st_size,
            hash_conteudo=self._calcular_hash(dados),
            descricao=descricao
        )
        
        self.indice[nome] = metadados
        self._salvar_indice()
        
        print(f"Salvo: {caminho} ({metadados.tamanho_bytes / 1024:.1f} KB)")
        return caminho
    
    def carregar(self, nome: str) -> Any:
        """Carrega dados pelo nome."""
        if nome not in self.indice:
            raise FileNotFoundError(f"Dados não encontrados: {nome}")
        
        metadados = self.indice[nome]
        serializador = self.SERIALIZADORES[metadados.tipo]
        
        # Buscar arquivo
        for subdir in ['dados', 'modelos', 'resultados']:
            caminho = self.diretorio_base / subdir / f"{nome}{serializador.extensao}"
            if caminho.exists():
                return serializador.carregar(caminho)
        
        raise FileNotFoundError(f"Arquivo não encontrado: {nome}")
    
    def existe(self, nome: str) -> bool:
        """Verifica se dados existem."""
        return nome in self.indice
    
    def listar(self, subdiretorio: str = None) -> List[MetadadosPersistencia]:
        """Lista dados persistidos."""
        return list(self.indice.values())
    
    def remover(self, nome: str) -> None:
        """Remove dados persistidos."""
        if nome not in self.indice:
            return
        
        metadados = self.indice[nome]
        serializador = self.SERIALIZADORES[metadados.tipo]
        
        for subdir in ['dados', 'modelos', 'resultados']:
            caminho = self.diretorio_base / subdir / f"{nome}{serializador.extensao}"
            if caminho.exists():
                caminho.unlink()
                break
        
        del self.indice[nome]
        self._salvar_indice()
    
    def salvar_modelo(self, modelo: Any, nome: str, metricas: Dict = None) -> Path:
        """Salva modelo com métricas."""
        dados = {'modelo': modelo, 'metricas': metricas or {}, 'data': datetime.now().isoformat()}
        return self.salvar(dados, nome, tipo='pickle', subdiretorio='modelos')
    
    def carregar_modelo(self, nome: str) -> Tuple[Any, Dict]:
        """Carrega modelo e métricas."""
        dados = self.carregar(nome)
        return dados['modelo'], dados.get('metricas', {})

def salvar_checkpoint(dados: Dict, caminho: Path) -> None:
    """Salva checkpoint de treinamento."""
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(caminho, 'wb') as f:
        pickle.dump(dados, f)

def carregar_checkpoint(caminho: Path) -> Optional[Dict]:
    """Carrega checkpoint se existir."""
    if not caminho.exists():
        return None
    with gzip.open(caminho, 'rb') as f:
        return pickle.load(f)

if __name__ == "__main__":
    gerenciador = GerenciadorPersistencia(Path("dados"))
    
    # Testar com DataFrame
    df = pd.DataFrame({
        'a': np.random.randn(100),
        'b': np.random.randn(100),
    }, index=pd.date_range("2020-01-01", periods=100))
    
    gerenciador.salvar(df, "teste_df", tipo='parquet', descricao='Dados de teste')
    
    df_carregado = gerenciador.carregar("teste_df")
    print(f"DataFrame carregado: {df_carregado.shape}")
    
    # Testar com modelo
    modelo_fake = {"tipo": "ARIMA", "ordem": (2, 1, 2), "coefs": [0.1, 0.2]}
    gerenciador.salvar_modelo(modelo_fake, "modelo_teste", {"rmse": 0.05})
    
    modelo, metricas = gerenciador.carregar_modelo("modelo_teste")
    print(f"Modelo carregado: {modelo}")
    print(f"Métricas: {metricas}")
    
    print("\nDados persistidos:")
    for m in gerenciador.listar():
        print(f"  - {m.nome}: {m.tipo} ({m.tamanho_bytes} bytes)")
