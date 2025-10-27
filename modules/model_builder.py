"""Machine Learning models for price prediction"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import warnings

warnings.filterwarnings('ignore')


def create_lstm_model(input_shape):
    """
    Crea un modelo LSTM para predicción de precios.
    
    Args:
        input_shape (tuple): Forma de entrada (timesteps, features)
        
    Returns:
        Sequential: Modelo LSTM compilado
    """
    model = Sequential([
        # Primera capa LSTM con 50 unidades
        LSTM(units=50, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),  # Dropout para evitar sobreajuste
        
        # Segunda capa LSTM con 50 unidades
        LSTM(units=50, return_sequences=True),
        Dropout(0.2),
        
        # Tercera capa LSTM con 50 unidades
        LSTM(units=50, return_sequences=False),
        Dropout(0.2),
        
        # Capa densa de salida
        Dense(units=25),
        Dense(units=1)  # Predicción de un solo valor (precio)
    ])
    
    # Compilar el modelo
    model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mae'])
    
    return model


def prepare_data_for_lstm(df, look_back=60, feature_col='close'):
    """
    Prepara los datos para entrenar el modelo LSTM.
    
    Args:
        df (pd.DataFrame): DataFrame con datos históricos
        look_back (int): Número de días históricos a usar para predecir
        feature_col (str): Nombre de la columna a predecir
        
    Returns:
        tuple: (X_train, y_train, scaler, last_sequence)
            - X_train: Datos de entrada para entrenamiento
            - y_train: Datos de salida para entrenamiento
            - scaler: Escalador MinMax usado
            - last_sequence: Última secuencia para predicción futura
    """
    # Extraer la columna de precios y eliminar NaN
    data = df[feature_col].values.reshape(-1, 1)
    
    # Eliminar NaN si existen
    data = data[~np.isnan(data).any(axis=1)]
    
    if len(data) < look_back + 10:
        raise ValueError(f"Datos insuficientes: se necesitan al menos {look_back + 10} días, tienes {len(data)}")
    
    # Normalizar los datos entre 0 y 1
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    
    # Crear secuencias de entrenamiento
    X_train = []
    y_train = []
    
    for i in range(look_back, len(scaled_data)):
        X_train.append(scaled_data[i-look_back:i, 0])
        y_train.append(scaled_data[i, 0])
    
    # Convertir a arrays numpy
    X_train = np.array(X_train)
    y_train = np.array(y_train)
    
    # Reshape para LSTM [samples, timesteps, features]
    X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
    
    # Guardar la última secuencia para predicción futura
    last_sequence = scaled_data[-look_back:]
    last_sequence = np.reshape(last_sequence, (1, look_back, 1))
    
    return X_train, y_train, scaler, last_sequence


def train_model(model, X_train, y_train, epochs=50, batch_size=32, validation_split=0.1):
    """
    Entrena el modelo LSTM.
    
    Args:
        model: Modelo LSTM a entrenar
        X_train: Datos de entrada
        y_train: Datos de salida
        epochs (int): Número de épocas de entrenamiento
        batch_size (int): Tamaño del lote
        validation_split (float): Porcentaje de datos para validación
        
    Returns:
        History: Historial de entrenamiento
    """
    # Early stopping para evitar sobreajuste
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True
    )
    
    # Validar datos de entrada
    if X_train is None or y_train is None:
        raise ValueError("X_train o y_train es None")
    
    if len(X_train) == 0 or len(y_train) == 0:
        raise ValueError("X_train o y_train están vacíos")
    
    # Entrenar el modelo
    try:
        history = model.fit(
            X_train,
            y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[early_stop],
            verbose=0  # Silencioso para no saturar la consola
        )
    except Exception as e:
        raise Exception(f"Error al entrenar el modelo: {str(e)}")
    
    return history


def predict_future_price(model, scaler, last_sequence, days_ahead=1):
    """
    Predice el precio futuro usando el modelo entrenado.
    
    Args:
        model: Modelo LSTM entrenado
        scaler: Escalador MinMax usado en el entrenamiento
        last_sequence: Última secuencia de datos normalizados
        days_ahead (int): Número de días hacia adelante a predecir
        
    Returns:
        float: Precio predicho
    """
    predictions = []
    current_sequence = last_sequence.copy()
    
    for _ in range(days_ahead):
        # Predecir el siguiente valor
        predicted_price = model.predict(current_sequence, verbose=0)
        predictions.append(predicted_price[0, 0])
        
        # Actualizar la secuencia para la siguiente predicción
        current_sequence = np.roll(current_sequence, -1)
        current_sequence[0, -1, 0] = predicted_price[0, 0]
    
    # Invertir la normalización
    predictions = np.array(predictions).reshape(-1, 1)
    predictions = scaler.inverse_transform(predictions)
    
    return predictions[-1, 0]


def predict_multiple_days(model, scaler, last_sequence, days_ahead=7):
    """
    Predice los precios para múltiples días futuros.
    
    Args:
        model: Modelo LSTM entrenado
        scaler: Escalador MinMax usado en el entrenamiento
        last_sequence: Última secuencia de datos normalizados
        days_ahead (int): Número de días hacia adelante a predecir
        
    Returns:
        list: Lista de precios predichos
    """
    predictions = []
    current_sequence = last_sequence.copy()
    
    for _ in range(days_ahead):
        # Predecir el siguiente valor
        predicted_price = model.predict(current_sequence, verbose=0)
        predictions.append(predicted_price[0, 0])
        
        # Actualizar la secuencia para la siguiente predicción
        current_sequence = np.roll(current_sequence, -1)
        current_sequence[0, -1, 0] = predicted_price[0, 0]
    
    # Invertir la normalización
    predictions = np.array(predictions).reshape(-1, 1)
    predictions = scaler.inverse_transform(predictions)
    
    return predictions.flatten().tolist()


def evaluate_model(model, X_test, y_test):
    """
    Evalúa el rendimiento del modelo.
    
    Args:
        model: Modelo LSTM entrenado
        X_test: Datos de prueba de entrada
        y_test: Datos de prueba de salida
        
    Returns:
        dict: Métricas de evaluación
    """
    loss, mae = model.evaluate(X_test, y_test, verbose=0)
    
    return {
        'loss': loss,
        'mae': mae
    }

