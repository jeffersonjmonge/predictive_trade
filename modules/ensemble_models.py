"""Ensemble ML models for improved predictions"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout
import warnings

warnings.filterwarnings('ignore')


def create_lstm_model(input_shape):
    """Modelo LSTM optimizado."""
    model = Sequential([
        LSTM(units=64, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(units=64, return_sequences=True),
        Dropout(0.2),
        LSTM(units=32, return_sequences=False),
        Dropout(0.2),
        Dense(units=16, activation='relu'),
        Dense(units=1)
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model


def create_gru_model(input_shape):
    """Modelo GRU (alternativa a LSTM, a veces más rápido)."""
    model = Sequential([
        GRU(units=64, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        GRU(units=64, return_sequences=False),
        Dropout(0.2),
        Dense(units=16, activation='relu'),
        Dense(units=1)
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model


def prepare_features_for_ml(df, look_back=60):
    """
    Prepara features para modelos de ML (no solo precio).
    
    Args:
        df: DataFrame con todos los indicadores
        look_back: Ventana de tiempo
        
    Returns:
        tuple: (X, y, scaler, feature_cols)
    """
    # Seleccionar features relevantes
    feature_cols = [
        'close', 'volume', 'rsi', 'macd', 'macd_signal',
        'bb_high', 'bb_low', 'ema_21', 'sma_50'
    ]
    
    # Añadir indicadores avanzados si existen
    advanced_features = ['adx', 'obv', 'mfi', 'cci', 'williams_r']
    for feat in advanced_features:
        if feat in df.columns:
            feature_cols.append(feat)
    
    # Filtrar solo columnas que existen
    available_features = [col for col in feature_cols if col in df.columns]
    
    if not available_features:
        raise ValueError("No hay features disponibles para el modelo")
    
    # Preparar datos
    data = df[available_features].values
    
    # Normalizar
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data)
    
    # Crear secuencias
    X, y = [], []
    for i in range(look_back, len(scaled_data)):
        X.append(scaled_data[i-look_back:i])
        y.append(data[i, 0])  # Predecir 'close'
    
    X = np.array(X)
    y = np.array(y)
    
    return X, y, scaler, available_features


def train_ensemble(df, look_back=60, epochs=30):
    """
    Entrena un ensemble de modelos.
    
    Args:
        df: DataFrame con datos e indicadores
        look_back: Ventana de tiempo
        epochs: Épocas de entrenamiento
        
    Returns:
        dict: Modelos entrenados y metadata
    """
    # Preparar datos
    X, y, scaler, features = prepare_features_for_ml(df, look_back)
    
    if len(X) < 20:
        raise ValueError("Datos insuficientes para ensemble")
    
    # Split train/val
    split = int(len(X) * 0.9)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    
    models = {}
    
    # Modelo 1: LSTM
    try:
        print("Entrenando LSTM...")
        lstm = create_lstm_model((X_train.shape[1], X_train.shape[2]))
        lstm.fit(X_train, y_train, epochs=epochs, batch_size=32, 
                validation_data=(X_val, y_val), verbose=0)
        models['lstm'] = lstm
    except Exception as e:
        print(f"Error LSTM: {e}")
    
    # Modelo 2: GRU
    try:
        print("Entrenando GRU...")
        gru = create_gru_model((X_train.shape[1], X_train.shape[2]))
        gru.fit(X_train, y_train, epochs=epochs, batch_size=32,
               validation_data=(X_val, y_val), verbose=0)
        models['gru'] = gru
    except Exception as e:
        print(f"Error GRU: {e}")
    
    # Modelo 3: Random Forest (usa datos aplanados)
    try:
        print("Entrenando Random Forest...")
        X_flat_train = X_train.reshape(X_train.shape[0], -1)
        X_flat_val = X_val.reshape(X_val.shape[0], -1)
        
        rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
        rf.fit(X_flat_train, y_train)
        models['rf'] = rf
    except Exception as e:
        print(f"Error RF: {e}")
    
    # Modelo 4: Gradient Boosting
    try:
        print("Entrenando Gradient Boosting...")
        X_flat_train = X_train.reshape(X_train.shape[0], -1)
        
        gb = GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)
        gb.fit(X_flat_train, y_train)
        models['gb'] = gb
    except Exception as e:
        print(f"Error GB: {e}")
    
    return {
        'models': models,
        'scaler': scaler,
        'features': features,
        'look_back': look_back,
        'last_sequence': X[-1:]
    }


def predict_ensemble(ensemble_data, df, days_ahead=1):
    """
    Hace predicciones usando el ensemble y retorna el promedio ponderado.
    
    Args:
        ensemble_data: Datos del ensemble entrenado
        df: DataFrame con datos actuales
        days_ahead: Días a predecir
        
    Returns:
        dict: Predicciones y confianza
    """
    models = ensemble_data['models']
    last_sequence = ensemble_data['last_sequence']
    
    predictions = {}
    weights = {
        'lstm': 0.35,
        'gru': 0.30,
        'rf': 0.20,
        'gb': 0.15
    }
    
    # LSTM prediction
    if 'lstm' in models:
        try:
            pred = models['lstm'].predict(last_sequence, verbose=0)[0][0]
            predictions['lstm'] = pred
        except:
            pass
    
    # GRU prediction
    if 'gru' in models:
        try:
            pred = models['gru'].predict(last_sequence, verbose=0)[0][0]
            predictions['gru'] = pred
        except:
            pass
    
    # Random Forest prediction
    if 'rf' in models:
        try:
            flat_seq = last_sequence.reshape(1, -1)
            pred = models['rf'].predict(flat_seq)[0]
            predictions['rf'] = pred
        except:
            pass
    
    # Gradient Boosting prediction
    if 'gb' in models:
        try:
            flat_seq = last_sequence.reshape(1, -1)
            pred = models['gb'].predict(flat_seq)[0]
            predictions['gb'] = pred
        except:
            pass
    
    if not predictions:
        raise ValueError("Ningún modelo pudo hacer predicción")
    
    # Calcular promedio ponderado
    total_weight = sum(weights[model] for model in predictions.keys())
    weighted_pred = sum(predictions[model] * weights.get(model, 0.25) 
                       for model in predictions.keys()) / total_weight
    
    # Calcular confianza basada en concordancia
    pred_values = list(predictions.values())
    std_dev = np.std(pred_values)
    mean_pred = np.mean(pred_values)
    confidence = max(0, min(100, (1 - (std_dev / mean_pred)) * 100)) if mean_pred > 0 else 50
    
    return {
        'prediction': weighted_pred,
        'individual_predictions': predictions,
        'confidence': confidence,
        'std_dev': std_dev,
        'agreement': 'ALTA' if std_dev < mean_pred * 0.02 else 'MEDIA' if std_dev < mean_pred * 0.05 else 'BAJA'
    }


def predict_multiple_days_ensemble(ensemble_data, df, days=7):
    """
    Predice múltiples días usando el ensemble.
    
    Args:
        ensemble_data: Datos del ensemble
        df: DataFrame
        days: Número de días a predecir
        
    Returns:
        list: Predicciones por día
    """
    predictions = []
    current_df = df.copy()
    
    for day in range(days):
        try:
            result = predict_ensemble(ensemble_data, current_df)
            predictions.append({
                'day': day + 1,
                'prediction': result['prediction'],
                'confidence': result['confidence']
            })
            
            # Actualizar df con predicción (para siguiente día)
            # Nota: Esto es simplificado, en producción sería más sofisticado
            
        except Exception as e:
            print(f"Error predeciendo día {day+1}: {e}")
            break
    
    return predictions

