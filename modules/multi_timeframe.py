"""Multi-timeframe analysis module"""

import pandas as pd
from datetime import datetime, timedelta
from modules.data_loader import load_data
from modules.technical_analysis import calculate_indicators
from modules.trading_logic import generate_signals, get_current_signal


def analyze_multiple_timeframes(ticker, end_date=None):
    """
    Analiza el activo en múltiples timeframes.
    
    Args:
        ticker (str): Símbolo del activo
        end_date (datetime): Fecha final (default: hoy)
        
    Returns:
        dict: Análisis de cada timeframe
    """
    if end_date is None:
        end_date = datetime.now()
    
    timeframes = {
        '1h': {'days': 7, 'interval': '1h'},
        '4h': {'days': 30, 'interval': '4h'},
        '1d': {'days': 365, 'interval': '1d'},
        '1w': {'days': 730, 'interval': '1wk'}
    }
    
    results = {}
    
    for tf_name, tf_config in timeframes.items():
        try:
            start_date = end_date - timedelta(days=tf_config['days'])
            df = load_data(ticker, start_date, end_date)
            
            if df.empty:
                results[tf_name] = {'error': 'No data'}
                continue
            
            # Calcular indicadores
            df = calculate_indicators(df)
            df = generate_signals(df)
            
            # Obtener señal actual
            signal, strength = get_current_signal(df)
            
            # Análisis de tendencia
            trend = analyze_trend(df)
            
            results[tf_name] = {
                'signal': signal,
                'strength': strength,
                'trend': trend,
                'rsi': df['rsi'].iloc[-1] if 'rsi' in df.columns else None,
                'macd': df['macd'].iloc[-1] if 'macd' in df.columns else None,
                'price': df['close'].iloc[-1]
            }
        
        except Exception as e:
            results[tf_name] = {'error': str(e)}
    
    return results


def analyze_trend(df):
    """
    Analiza la tendencia del timeframe.
    
    Args:
        df: DataFrame con indicadores
        
    Returns:
        str: Tendencia (ALCISTA, BAJISTA, LATERAL)
    """
    if len(df) < 50:
        return 'INSUFICIENTE'
    
    # Comparar precio con medias móviles
    current_price = df['close'].iloc[-1]
    sma_50 = df['sma_50'].iloc[-1] if 'sma_50' in df.columns else None
    ema_21 = df['ema_21'].iloc[-1] if 'ema_21' in df.columns else None
    
    if sma_50 is None or ema_21 is None or pd.isna(sma_50) or pd.isna(ema_21):
        return 'NEUTRAL'
    
    # Tendencia alcista fuerte
    if current_price > ema_21 > sma_50:
        return 'ALCISTA FUERTE'
    elif current_price > sma_50:
        return 'ALCISTA'
    # Tendencia bajista fuerte
    elif current_price < ema_21 < sma_50:
        return 'BAJISTA FUERTE'
    elif current_price < sma_50:
        return 'BAJISTA'
    else:
        return 'LATERAL'


def get_timeframe_confluence(mtf_analysis):
    """
    Determina confluencia entre timeframes.
    
    Args:
        mtf_analysis: Resultados de análisis multi-timeframe
        
    Returns:
        dict: Análisis de confluencia
    """
    # Contar señales por tipo
    buy_signals = 0
    sell_signals = 0
    hold_signals = 0
    
    valid_timeframes = 0
    
    for tf, data in mtf_analysis.items():
        if 'error' in data:
            continue
        
        valid_timeframes += 1
        signal = data['signal']
        
        if signal in ['BUY', 'STRONG_BUY']:
            buy_signals += 1
        elif signal in ['SELL', 'STRONG_SELL']:
            sell_signals += 1
        else:
            hold_signals += 1
    
    if valid_timeframes == 0:
        return {
            'action': 'HOLD',
            'confidence': 'BAJA',
            'agreement': 0,
            'description': 'Sin datos suficientes'
        }
    
    # Calcular acuerdo
    max_signals = max(buy_signals, sell_signals, hold_signals)
    agreement = (max_signals / valid_timeframes) * 100
    
    # Determinar acción
    if buy_signals > sell_signals and buy_signals > hold_signals:
        action = 'BUY'
        if agreement >= 75:
            confidence = 'MUY ALTA'
        elif agreement >= 50:
            confidence = 'ALTA'
        else:
            confidence = 'MEDIA'
    elif sell_signals > buy_signals and sell_signals > hold_signals:
        action = 'SELL'
        if agreement >= 75:
            confidence = 'MUY ALTA'
        elif agreement >= 50:
            confidence = 'ALTA'
        else:
            confidence = 'MEDIA'
    else:
        action = 'HOLD'
        confidence = 'BAJA'
    
    description = f"{max_signals}/{valid_timeframes} timeframes en acuerdo"
    
    return {
        'action': action,
        'confidence': confidence,
        'agreement': agreement,
        'buy_signals': buy_signals,
        'sell_signals': sell_signals,
        'hold_signals': hold_signals,
        'description': description
    }


def generate_mtf_recommendation(confluence):
    """
    Genera recomendación basada en confluencia de timeframes.
    
    Args:
        confluence: Análisis de confluencia
        
    Returns:
        str: Recomendación detallada
    """
    action = confluence['action']
    confidence = confluence['confidence']
    agreement = confluence['agreement']
    
    if action == 'BUY' and confidence in ['ALTA', 'MUY ALTA']:
        return f"""
        🟢 **SEÑAL DE COMPRA MULTI-TIMEFRAME**
        
        **Confianza**: {confidence} ({agreement:.0f}% de acuerdo)
        **Confluencia**: {confluence['buy_signals']} timeframes alcistas
        
        💡 **Interpretación:**
        Múltiples timeframes confirman tendencia alcista. Esta es una señal 
        de alta probabilidad. Considera entrar con gestión de riesgo adecuada.
        
        ⚡ **Plan:**
        1. Espera confirmación en timeframe menor (1h o 4h)
        2. Entra cuando timeframe menor también gire alcista
        3. Usa stop-loss del timeframe diario
        4. Take-profit basado en resistencias mayores
        """
    
    elif action == 'SELL' and confidence in ['ALTA', 'MUY ALTA']:
        return f"""
        🔴 **SEÑAL DE VENTA MULTI-TIMEFRAME**
        
        **Confianza**: {confidence} ({agreement:.0f}% de acuerdo)
        **Confluencia**: {confluence['sell_signals']} timeframes bajistas
        
        💡 **Interpretación:**
        Múltiples timeframes confirman tendencia bajista. Si tienes posición 
        larga, considera salir. Si operas shorts, puede ser oportunidad.
        
        ⚡ **Plan:**
        1. Si tienes posición: Sal o ajusta stop-loss muy cerca
        2. Para shorts: Espera pullback en timeframe menor
        3. Usa stop-loss ajustado
        4. Take-profit en soportes importantes
        """
    
    else:
        return f"""
        ⚪ **SEÑAL MIXTA - PRECAUCIÓN**
        
        **Confianza**: {confidence} ({agreement:.0f}% de acuerdo)
        
        💡 **Interpretación:**
        Los timeframes NO están en acuerdo. Esto indica:
        - Posible cambio de tendencia
        - Consolidación/lateralización
        - Condiciones no claras
        
        ⚡ **Plan:**
        1. NO entrar en nuevas posiciones
        2. Esperar claridad
        3. Si tienes posición: Ajustar stop-loss a break-even
        4. Monitorear para siguiente oportunidad clara
        """

