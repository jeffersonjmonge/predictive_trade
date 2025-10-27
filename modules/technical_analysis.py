"""Technical analysis module"""

import pandas as pd
import ta


def calculate_indicators(df):
    """
    Calcula indicadores técnicos clave y los añade al DataFrame.
    
    Args:
        df (pd.DataFrame): DataFrame con datos OHLCV
        
    Returns:
        pd.DataFrame: DataFrame enriquecido con indicadores técnicos
    """
    # Crear una copia para no modificar el original
    df = df.copy()
    
    # Asegurar que las columnas estén en minúsculas
    df.columns = df.columns.str.lower()
    
    # ========== MEDIAS MÓVILES ==========
    # SMA (Simple Moving Average) de 50 períodos
    df['sma_50'] = ta.trend.sma_indicator(df['close'], window=50)
    
    # EMA (Exponential Moving Average) de 21 períodos
    df['ema_21'] = ta.trend.ema_indicator(df['close'], window=21)
    
    # ========== INDICADORES DE MOMENTO ==========
    # RSI (Relative Strength Index) de 14 períodos
    df['rsi'] = ta.momentum.rsi(df['close'], window=14)
    
    # Estocástico (%K y %D)
    stoch = ta.momentum.StochasticOscillator(
        high=df['high'],
        low=df['low'],
        close=df['close'],
        window=14,
        smooth_window=3
    )
    df['stoch_k'] = stoch.stoch()
    df['stoch_d'] = stoch.stoch_signal()
    
    # ========== INDICADORES DE TENDENCIA ==========
    # MACD (Moving Average Convergence Divergence)
    macd = ta.trend.MACD(
        close=df['close'],
        window_slow=26,
        window_fast=12,
        window_sign=9
    )
    df['macd'] = macd.macd()
    df['macd_signal'] = macd.macd_signal()
    df['macd_diff'] = macd.macd_diff()
    
    # ========== INDICADORES DE VOLATILIDAD ==========
    # Bandas de Bollinger
    bollinger = ta.volatility.BollingerBands(
        close=df['close'],
        window=20,
        window_dev=2
    )
    df['bb_high'] = bollinger.bollinger_hband()
    df['bb_mid'] = bollinger.bollinger_mavg()
    df['bb_low'] = bollinger.bollinger_lband()
    
    # ========== INDICADORES ADICIONALES ==========
    # ATR (Average True Range) - útil para medir volatilidad
    df['atr'] = ta.volatility.average_true_range(
        high=df['high'],
        low=df['low'],
        close=df['close'],
        window=14
    )
    
    return df


def get_indicator_summary(df):
    """
    Obtiene un resumen de los indicadores clave del último día.
    
    Args:
        df (pd.DataFrame): DataFrame con indicadores calculados
        
    Returns:
        dict: Diccionario con los valores actuales de los indicadores
    """
    if df.empty:
        return {}
    
    # Obtener la última fila (datos más recientes)
    last_row = df.iloc[-1]
    
    summary = {
        'RSI': round(last_row['rsi'], 2) if pd.notna(last_row['rsi']) else None,
        'MACD': round(last_row['macd'], 4) if pd.notna(last_row['macd']) else None,
        'MACD Signal': round(last_row['macd_signal'], 4) if pd.notna(last_row['macd_signal']) else None,
        'Estocástico %K': round(last_row['stoch_k'], 2) if pd.notna(last_row['stoch_k']) else None,
        'Estocástico %D': round(last_row['stoch_d'], 2) if pd.notna(last_row['stoch_d']) else None,
        'SMA 50': round(last_row['sma_50'], 2) if pd.notna(last_row['sma_50']) else None,
        'EMA 21': round(last_row['ema_21'], 2) if pd.notna(last_row['ema_21']) else None,
        'Precio': round(last_row['close'], 2),
        'ATR': round(last_row['atr'], 2) if pd.notna(last_row['atr']) else None
    }
    
    return summary


def interpret_rsi(rsi_value):
    """
    Interpreta el valor del RSI.
    
    Args:
        rsi_value (float): Valor del RSI
        
    Returns:
        str: Interpretación del RSI
    """
    if rsi_value is None or pd.isna(rsi_value):
        return "Sin datos"
    
    if rsi_value > 70:
        return "Sobrecompra ⚠️"
    elif rsi_value < 30:
        return "Sobreventa ⚠️"
    else:
        return "Neutral ✓"


def interpret_macd(macd, macd_signal):
    """
    Interpreta el MACD comparándolo con su línea de señal.
    
    Args:
        macd (float): Valor del MACD
        macd_signal (float): Valor de la línea de señal del MACD
        
    Returns:
        str: Interpretación del MACD
    """
    if macd is None or macd_signal is None:
        return "Sin datos"
    
    if pd.isna(macd) or pd.isna(macd_signal):
        return "Sin datos"
    
    if macd > macd_signal:
        return "Alcista 📈"
    else:
        return "Bajista 📉"

