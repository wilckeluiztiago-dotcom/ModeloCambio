#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Módulo 23: Redes Neurais para Séries Temporais
Modelo Híbrido ARIMAX/VECM para Previsão do Câmbio USD/BRL

Autor: Luiz Tiago Wilcke
Data: 2026
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

@dataclass
class ConfiguracaoLSTM:
    tamanho_sequencia: int = 60
    unidades: List[int] = field(default_factory=lambda: [128, 64, 32])
    dropout: float = 0.2
    learning_rate: float = 0.001
    batch_size: int = 32
    epochs: int = 100
    early_stopping_patience: int = 15
    usar_attention: bool = True

@dataclass
class ResultadoRedeNeural:
    historico_treino: Dict[str, List[float]]
    previsoes: np.ndarray
    metricas: Dict[str, float]
    modelo_path: Optional[str]

class PreparadorDadosLSTM:
    """Prepara dados para redes LSTM."""
    
    @staticmethod
    def criar_sequencias(dados: np.ndarray, tamanho_seq: int, 
                         horizonte: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        X, y = [], []
        for i in range(len(dados) - tamanho_seq - horizonte + 1):
            X.append(dados[i:i+tamanho_seq])
            y.append(dados[i+tamanho_seq:i+tamanho_seq+horizonte])
        return np.array(X), np.array(y)
    
    @staticmethod
    def criar_sequencias_multivariado(dados: np.ndarray, alvo_idx: int,
                                       tamanho_seq: int) -> Tuple[np.ndarray, np.ndarray]:
        n, k = dados.shape
        X, y = [], []
        for i in range(n - tamanho_seq):
            X.append(dados[i:i+tamanho_seq])
            y.append(dados[i+tamanho_seq, alvo_idx])
        return np.array(X), np.array(y)
    
    @staticmethod
    def dividir_treino_teste(X: np.ndarray, y: np.ndarray, 
                             proporcao_teste: float = 0.2) -> Tuple:
        n = len(X)
        idx_corte = int(n * (1 - proporcao_teste))
        return X[:idx_corte], X[idx_corte:], y[:idx_corte], y[idx_corte:]

class ModeloLSTM:
    """Modelo LSTM para séries temporais."""
    
    def __init__(self, config: ConfiguracaoLSTM = None):
        self.config = config or ConfiguracaoLSTM()
        self.modelo = None
        self.historico = None
        self.scaler = None
    
    def construir_modelo(self, input_shape: Tuple[int, int]) -> None:
        """Constrói arquitetura LSTM."""
        try:
            import tensorflow as tf
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
            from tensorflow.keras.layers import Bidirectional, MultiHeadAttention
            from tensorflow.keras.layers import LayerNormalization, GlobalAveragePooling1D
            
            modelo = Sequential()
            modelo.add(Input(shape=input_shape))
            
            for i, unidades in enumerate(self.config.unidades):
                return_seq = i < len(self.config.unidades) - 1 or self.config.usar_attention
                modelo.add(LSTM(unidades, return_sequences=return_seq))
                modelo.add(Dropout(self.config.dropout))
            
            if self.config.usar_attention:
                modelo.add(GlobalAveragePooling1D())
            
            modelo.add(Dense(32, activation='relu'))
            modelo.add(Dense(1))
            
            modelo.compile(
                optimizer=tf.keras.optimizers.Adam(self.config.learning_rate),
                loss='mse',
                metrics=['mae']
            )
            
            self.modelo = modelo
        except ImportError:
            print("TensorFlow não disponível. Usando modelo simplificado.")
            self.modelo = None
    
    def ajustar(self, X_treino: np.ndarray, y_treino: np.ndarray,
                X_val: np.ndarray = None, y_val: np.ndarray = None) -> Dict:
        """Treina o modelo."""
        if self.modelo is None:
            self.construir_modelo((X_treino.shape[1], X_treino.shape[2]))
        
        if self.modelo is None:
            return self._ajustar_simplificado(X_treino, y_treino)
        
        try:
            from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
            
            callbacks = [
                EarlyStopping(patience=self.config.early_stopping_patience, restore_best_weights=True),
                ReduceLROnPlateau(factor=0.5, patience=5)
            ]
            
            validation_data = (X_val, y_val) if X_val is not None else None
            
            historico = self.modelo.fit(
                X_treino, y_treino,
                epochs=self.config.epochs,
                batch_size=self.config.batch_size,
                validation_data=validation_data,
                callbacks=callbacks,
                verbose=0
            )
            
            self.historico = historico.history
            return self.historico
        except Exception as e:
            print(f"Erro no treino: {e}")
            return self._ajustar_simplificado(X_treino, y_treino)
    
    def _ajustar_simplificado(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Modelo linear simplificado como fallback."""
        X_flat = X.reshape(X.shape[0], -1)
        self._coefs = np.linalg.lstsq(X_flat, y.ravel(), rcond=None)[0]
        self._X_shape = X.shape[1:]
        return {'loss': [np.mean((X_flat @ self._coefs - y.ravel())**2)]}
    
    def prever(self, X: np.ndarray) -> np.ndarray:
        """Gera previsões."""
        if self.modelo is not None:
            return self.modelo.predict(X, verbose=0).flatten()
        else:
            X_flat = X.reshape(X.shape[0], -1)
            return X_flat @ self._coefs

class ModeloGRU:
    """Modelo GRU para séries temporais."""
    
    def __init__(self, config: ConfiguracaoLSTM = None):
        self.config = config or ConfiguracaoLSTM()
        self.modelo = None
    
    def construir_modelo(self, input_shape: Tuple[int, int]) -> None:
        try:
            import tensorflow as tf
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import GRU, Dense, Dropout
            
            modelo = Sequential()
            for i, unidades in enumerate(self.config.unidades):
                return_seq = i < len(self.config.unidades) - 1
                if i == 0:
                    modelo.add(GRU(unidades, return_sequences=return_seq, input_shape=input_shape))
                else:
                    modelo.add(GRU(unidades, return_sequences=return_seq))
                modelo.add(Dropout(self.config.dropout))
            
            modelo.add(Dense(1))
            modelo.compile(optimizer='adam', loss='mse')
            self.modelo = modelo
        except ImportError:
            self.modelo = None
    
    def ajustar(self, X: np.ndarray, y: np.ndarray, **kwargs) -> Dict:
        if self.modelo is None:
            self.construir_modelo((X.shape[1], X.shape[2]))
        
        if self.modelo is not None:
            self.modelo.fit(X, y, epochs=self.config.epochs, 
                           batch_size=self.config.batch_size, verbose=0)
            return {'status': 'ok'}
        return {'status': 'fallback'}
    
    def prever(self, X: np.ndarray) -> np.ndarray:
        if self.modelo is not None:
            return self.modelo.predict(X, verbose=0).flatten()
        return np.zeros(len(X))

class ModeloTransformer:
    """Transformer simplificado para séries temporais."""
    
    def __init__(self, d_model: int = 64, n_heads: int = 4, n_layers: int = 2):
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.modelo = None
    
    def construir_modelo(self, input_shape: Tuple[int, int]) -> None:
        try:
            import tensorflow as tf
            from tensorflow.keras.models import Model
            from tensorflow.keras.layers import Input, Dense, Dropout
            from tensorflow.keras.layers import MultiHeadAttention, LayerNormalization
            from tensorflow.keras.layers import GlobalAveragePooling1D
            
            inputs = Input(shape=input_shape)
            x = Dense(self.d_model)(inputs)
            
            for _ in range(self.n_layers):
                attn_output = MultiHeadAttention(
                    num_heads=self.n_heads, 
                    key_dim=self.d_model // self.n_heads
                )(x, x)
                x = LayerNormalization()(x + attn_output)
                ff = Dense(self.d_model * 2, activation='relu')(x)
                ff = Dense(self.d_model)(ff)
                x = LayerNormalization()(x + ff)
            
            x = GlobalAveragePooling1D()(x)
            x = Dense(32, activation='relu')(x)
            outputs = Dense(1)(x)
            
            self.modelo = Model(inputs, outputs)
            self.modelo.compile(optimizer='adam', loss='mse')
        except ImportError:
            self.modelo = None
    
    def ajustar(self, X: np.ndarray, y: np.ndarray, epochs: int = 50) -> Dict:
        if self.modelo is None:
            self.construir_modelo((X.shape[1], X.shape[2]))
        
        if self.modelo is not None:
            self.modelo.fit(X, y, epochs=epochs, batch_size=32, verbose=0)
            return {'status': 'ok'}
        return {'status': 'fallback'}
    
    def prever(self, X: np.ndarray) -> np.ndarray:
        if self.modelo is not None:
            return self.modelo.predict(X, verbose=0).flatten()
        return np.zeros(len(X))

def criar_modelo_temporal(tipo: str = 'lstm', config: ConfiguracaoLSTM = None):
    """Factory para criar modelos de redes neurais."""
    config = config or ConfiguracaoLSTM()
    
    if tipo.lower() == 'lstm':
        return ModeloLSTM(config)
    elif tipo.lower() == 'gru':
        return ModeloGRU(config)
    elif tipo.lower() == 'transformer':
        return ModeloTransformer()
    else:
        raise ValueError(f"Tipo desconhecido: {tipo}")

if __name__ == "__main__":
    np.random.seed(42)
    n = 500
    dados = np.sin(np.linspace(0, 20, n)) + np.random.randn(n) * 0.1
    
    # Preparar dados
    preparador = PreparadorDadosLSTM()
    X, y = preparador.criar_sequencias(dados.reshape(-1, 1), tamanho_seq=30)
    X_treino, X_teste, y_treino, y_teste = preparador.dividir_treino_teste(X, y)
    
    print(f"X_treino shape: {X_treino.shape}")
    print(f"y_treino shape: {y_treino.shape}")
    
    # Treinar modelo
    config = ConfiguracaoLSTM(epochs=10, unidades=[32, 16])
    modelo = ModeloLSTM(config)
    historico = modelo.ajustar(X_treino, y_treino, X_teste, y_teste)
    
    # Previsão
    previsoes = modelo.prever(X_teste)
    erro = np.mean((previsoes - y_teste.flatten())**2)
    print(f"MSE teste: {erro:.4f}")
