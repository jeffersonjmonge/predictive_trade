"""Trading signals logic"""

import pandas as pd
import numpy as np


def generate_signals(df):
    """
    Genera señales de trading basadas en confluencia de indicadores técnicos.
    
    Estrategia de confluencia:
    - COMPRA: Cruce de EMA(21) > SMA(50) Y RSI < 40 Y MACD cruza hacia arriba
    - VENTA: Cruce de EMA(21) < SMA(50) Y RSI > 60 Y MACD cruza hacia abajo
    - MANTENER: Cualquier otro caso
    
    Args:
        df (pd.DataFrame): DataFrame con indicadores técnicos calculados
        
    Returns:
        pd.DataFrame: DataFrame con columna 'Signal' añadida
    """
    df = df.copy()
    
    # Inicializar columna de señales
    df['signal'] = 'HOLD'
    df['signal_strength'] = 0  # Fuerza de la señal (0-3)
    
    # Verificar que tenemos suficientes datos
    if len(df) < 2:
        return df
    
    # Calcular cruces de medias móviles
    df['ema_above_sma'] = df['ema_21'] > df['sma_50']
    df['ema_above_sma_prev'] = df['ema_above_sma'].shift(1)
    
    # Cruce alcista: EMA cruza hacia arriba de SMA
    df['bullish_cross'] = (df['ema_above_sma'] == True) & (df['ema_above_sma_prev'] == False)
    
    # Cruce bajista: EMA cruza hacia abajo de SMA
    df['bearish_cross'] = (df['ema_above_sma'] == False) & (df['ema_above_sma_prev'] == True)
    
    # Calcular cruces de MACD
    df['macd_above_signal'] = df['macd'] > df['macd_signal']
    df['macd_above_signal_prev'] = df['macd_above_signal'].shift(1)
    
    # MACD cruza hacia arriba de su señal
    df['macd_bullish_cross'] = (df['macd_above_signal'] == True) & (df['macd_above_signal_prev'] == False)
    
    # MACD cruza hacia abajo de su señal
    df['macd_bearish_cross'] = (df['macd_above_signal'] == False) & (df['macd_above_signal_prev'] == True)
    
    # ========== GENERAR SEÑALES DE COMPRA ==========
    # Condición principal: Cruce alcista de EMA sobre SMA
    buy_condition_1 = df['bullish_cross'] | df['ema_above_sma']
    
    # Condición de momento: RSI en zona de sobreventa o neutral bajo
    buy_condition_2 = df['rsi'] < 40
    
    # Condición de confirmación: MACD cruza hacia arriba o está por encima
    buy_condition_3 = df['macd_bullish_cross'] | df['macd_above_signal']
    
    # Señal de compra fuerte (confluencia total)
    strong_buy = buy_condition_1 & buy_condition_2 & buy_condition_3
    
    # Señal de compra moderada (al menos 2 condiciones)
    moderate_buy = (
        (buy_condition_1 & buy_condition_2) |
        (buy_condition_1 & buy_condition_3) |
        (buy_condition_2 & buy_condition_3)
    ) & ~strong_buy
    
    # ========== GENERAR SEÑALES DE VENTA ==========
    # Condición principal: Cruce bajista de EMA bajo SMA
    sell_condition_1 = df['bearish_cross'] | (~df['ema_above_sma'])
    
    # Condición de momento: RSI en zona de sobrecompra o neutral alto
    sell_condition_2 = df['rsi'] > 60
    
    # Condición de confirmación: MACD cruza hacia abajo o está por debajo
    sell_condition_3 = df['macd_bearish_cross'] | (~df['macd_above_signal'])
    
    # Señal de venta fuerte (confluencia total)
    strong_sell = sell_condition_1 & sell_condition_2 & sell_condition_3
    
    # Señal de venta moderada (al menos 2 condiciones)
    moderate_sell = (
        (sell_condition_1 & sell_condition_2) |
        (sell_condition_1 & sell_condition_3) |
        (sell_condition_2 & sell_condition_3)
    ) & ~strong_sell
    
    # Asignar señales
    df.loc[strong_buy, 'signal'] = 'STRONG_BUY'
    df.loc[strong_buy, 'signal_strength'] = 3
    
    df.loc[moderate_buy, 'signal'] = 'BUY'
    df.loc[moderate_buy, 'signal_strength'] = 2
    
    df.loc[strong_sell, 'signal'] = 'STRONG_SELL'
    df.loc[strong_sell, 'signal_strength'] = -3
    
    df.loc[moderate_sell, 'signal'] = 'SELL'
    df.loc[moderate_sell, 'signal_strength'] = -2
    
    # Limpiar columnas auxiliares
    columns_to_drop = [
        'ema_above_sma', 'ema_above_sma_prev', 'bullish_cross', 'bearish_cross',
        'macd_above_signal', 'macd_above_signal_prev', 'macd_bullish_cross', 'macd_bearish_cross'
    ]
    df = df.drop(columns=columns_to_drop, errors='ignore')
    
    return df


def get_current_signal(df):
    """
    Obtiene la señal actual (último día disponible).
    
    Args:
        df (pd.DataFrame): DataFrame con señales generadas
        
    Returns:
        tuple: (signal, signal_strength)
    """
    if df.empty or 'signal' not in df.columns:
        return 'HOLD', 0
    
    last_row = df.iloc[-1]
    return last_row['signal'], last_row['signal_strength']


def get_signal_emoji(signal):
    """
    Obtiene el emoji correspondiente a la señal.
    
    Args:
        signal (str): Señal de trading
        
    Returns:
        str: Emoji correspondiente
    """
    emoji_map = {
        'STRONG_BUY': '🟢🟢',
        'BUY': '🟢',
        'HOLD': '⚪',
        'SELL': '🔴',
        'STRONG_SELL': '🔴🔴'
    }
    return emoji_map.get(signal, '⚪')


def get_signal_color(signal):
    """
    Obtiene el color correspondiente a la señal para visualización.
    
    Args:
        signal (str): Señal de trading
        
    Returns:
        str: Color en formato hex
    """
    color_map = {
        'STRONG_BUY': '#00CC00',
        'BUY': '#66FF66',
        'HOLD': '#FFD700',
        'SELL': '#FF6666',
        'STRONG_SELL': '#CC0000'
    }
    return color_map.get(signal, '#FFD700')


def generate_recommendation(signal, predicted_price, current_price, indicator_summary):
    """
    Genera una recomendación detallada basada en la señal y el modelo predictivo.
    
    Args:
        signal (str): Señal de trading
        predicted_price (float): Precio predicho por el modelo
        current_price (float): Precio actual
        indicator_summary (dict): Resumen de indicadores técnicos
        
    Returns:
        str: Texto de recomendación
    """
    price_change = ((predicted_price - current_price) / current_price) * 100
    
    # Determinar tendencia predicha
    if price_change > 2:
        trend = "fuertemente alcista"
    elif price_change > 0:
        trend = "alcista"
    elif price_change > -2:
        trend = "bajista"
    else:
        trend = "fuertemente bajista"
    
    # Construir recomendación
    if signal in ['STRONG_BUY', 'BUY']:
        recommendation = f"""
        **Recomendación: {signal.replace('_', ' ')} {get_signal_emoji(signal)}**
        
        Basado en la confluencia de indicadores técnicos y nuestro modelo de IA:
        
        📊 **Análisis Técnico:**
        - Cruce de Medias Móviles indica tendencia alcista
        - RSI en {indicator_summary.get('RSI', 'N/A')}: zona favorable para entrada
        - MACD muestra momentum positivo
        
        🤖 **Predicción del Modelo:**
        - Precio actual: ${current_price:.2f}
        - Precio predicho (próximo día): ${predicted_price:.2f}
        - Cambio esperado: {price_change:+.2f}%
        - Tendencia: {trend}
        
        💡 **Sugerencia:** Los indicadores sugieren una oportunidad de compra. 
        Considere establecer un stop-loss y tomar ganancias parciales en niveles de resistencia.
        """
    
    elif signal in ['STRONG_SELL', 'SELL']:
        recommendation = f"""
        **Recomendación: {signal.replace('_', ' ')} {get_signal_emoji(signal)}**
        
        Basado en la confluencia de indicadores técnicos y nuestro modelo de IA:
        
        📊 **Análisis Técnico:**
        - Cruce de Medias Móviles indica tendencia bajista
        - RSI en {indicator_summary.get('RSI', 'N/A')}: zona de sobrecompra o presión vendedora
        - MACD muestra momentum negativo
        
        🤖 **Predicción del Modelo:**
        - Precio actual: ${current_price:.2f}
        - Precio predicho (próximo día): ${predicted_price:.2f}
        - Cambio esperado: {price_change:+.2f}%
        - Tendencia: {trend}
        
        💡 **Sugerencia:** Los indicadores sugieren tomar ganancias o evitar nuevas posiciones.
        Si tiene posición abierta, considere reducir exposición o establecer stop-loss ajustado.
        """
    
    else:  # HOLD
        recommendation = f"""
        **Recomendación: MANTENER {get_signal_emoji(signal)}**
        
        Basado en la confluencia de indicadores técnicos y nuestro modelo de IA:
        
        📊 **Análisis Técnico:**
        - No hay señales claras de confluencia
        - RSI en {indicator_summary.get('RSI', 'N/A')}: zona neutral
        - Indicadores mixtos sugieren cautela
        
        🤖 **Predicción del Modelo:**
        - Precio actual: ${current_price:.2f}
        - Precio predicho (próximo día): ${predicted_price:.2f}
        - Cambio esperado: {price_change:+.2f}%
        - Tendencia: {trend}
        
        💡 **Sugerencia:** Espere señales más claras antes de tomar acción.
        Monitoree los niveles clave de soporte y resistencia.
        """
    
    return recommendation

