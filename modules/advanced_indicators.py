"""Advanced technical indicators"""

import pandas as pd
import numpy as np
import ta


def calculate_advanced_indicators(df):
    """
    Calcula indicadores técnicos avanzados adicionales.
    
    Args:
        df (pd.DataFrame): DataFrame con datos OHLCV básicos
        
    Returns:
        pd.DataFrame: DataFrame enriquecido con indicadores avanzados
    """
    df = df.copy()
    
    # ========== INDICADORES DE TENDENCIA AVANZADOS ==========
    
    # ADX (Average Directional Index) - Fuerza de la tendencia
    adx_indicator = ta.trend.ADXIndicator(
        high=df['high'],
        low=df['low'],
        close=df['close'],
        window=14
    )
    df['adx'] = adx_indicator.adx()
    df['adx_pos'] = adx_indicator.adx_pos()
    df['adx_neg'] = adx_indicator.adx_neg()
    
    # Parabolic SAR - Stop and Reverse
    df['psar'] = ta.trend.PSARIndicator(
        high=df['high'],
        low=df['low'],
        close=df['close']
    ).psar()
    
    # Ichimoku Cloud
    ichimoku = ta.trend.IchimokuIndicator(
        high=df['high'],
        low=df['low']
    )
    df['ichimoku_a'] = ichimoku.ichimoku_a()
    df['ichimoku_b'] = ichimoku.ichimoku_b()
    df['ichimoku_base'] = ichimoku.ichimoku_base_line()
    df['ichimoku_conv'] = ichimoku.ichimoku_conversion_line()
    
    # ========== INDICADORES DE VOLUMEN ==========
    
    # OBV (On-Balance Volume)
    df['obv'] = ta.volume.OnBalanceVolumeIndicator(
        close=df['close'],
        volume=df['volume']
    ).on_balance_volume()
    
    # Volume Weighted Average Price (VWAP)
    df['vwap'] = calculate_vwap(df)
    
    # Money Flow Index (MFI)
    df['mfi'] = ta.volume.MFIIndicator(
        high=df['high'],
        low=df['low'],
        close=df['close'],
        volume=df['volume'],
        window=14
    ).money_flow_index()
    
    # ========== INDICADORES DE VOLATILIDAD ADICIONALES ==========
    
    # Keltner Channel
    keltner = ta.volatility.KeltnerChannel(
        high=df['high'],
        low=df['low'],
        close=df['close']
    )
    df['keltner_high'] = keltner.keltner_channel_hband()
    df['keltner_mid'] = keltner.keltner_channel_mband()
    df['keltner_low'] = keltner.keltner_channel_lband()
    
    # Donchian Channel
    donchian = ta.volatility.DonchianChannel(
        high=df['high'],
        low=df['low'],
        close=df['close']
    )
    df['donchian_high'] = donchian.donchian_channel_hband()
    df['donchian_mid'] = donchian.donchian_channel_mband()
    df['donchian_low'] = donchian.donchian_channel_lband()
    
    # ========== INDICADORES CUSTOMIZADOS ==========
    
    # Supertrend
    df['supertrend'], df['supertrend_direction'] = calculate_supertrend(df)
    
    # Market Regime (Alcista, Bajista, Lateral)
    df['market_regime'] = identify_market_regime(df)
    
    # Tendencia de Volumen
    df['volume_trend'] = ta.trend.sma_indicator(df['volume'], window=20)
    df['volume_ratio'] = df['volume'] / df['volume_trend']
    
    # Rate of Change (ROC)
    df['roc'] = ta.momentum.roc(df['close'], window=12)
    
    # Williams %R
    df['williams_r'] = ta.momentum.williams_r(
        high=df['high'],
        low=df['low'],
        close=df['close'],
        lbp=14
    )
    
    # Commodity Channel Index (CCI)
    df['cci'] = ta.trend.cci(
        high=df['high'],
        low=df['low'],
        close=df['close'],
        window=20
    )
    
    # True Strength Index (TSI)
    df['tsi'] = ta.momentum.tsi(df['close'], window_slow=25, window_fast=13)
    
    # Fibonacci Levels
    fib_levels = calculate_fibonacci_levels(df)
    for level, value in fib_levels.items():
        df[f'fib_{level}'] = value
    
    return df


def calculate_vwap(df):
    """Calcula Volume Weighted Average Price."""
    typical_price = (df['high'] + df['low'] + df['close']) / 3
    return (typical_price * df['volume']).cumsum() / df['volume'].cumsum()


def calculate_supertrend(df, period=10, multiplier=3):
    """
    Calcula el indicador Supertrend.
    
    Args:
        df: DataFrame con datos OHLC
        period: Período para ATR
        multiplier: Multiplicador para las bandas
        
    Returns:
        tuple: (supertrend, direction)
    """
    # Calcular ATR
    atr = ta.volatility.average_true_range(
        high=df['high'],
        low=df['low'],
        close=df['close'],
        window=period
    )
    
    # Calcular bandas básicas
    hl2 = (df['high'] + df['low']) / 2
    basic_upperband = hl2 + (multiplier * atr)
    basic_lowerband = hl2 - (multiplier * atr)
    
    # Inicializar arrays
    supertrend = pd.Series(index=df.index, dtype='float64')
    direction = pd.Series(index=df.index, dtype='int64')
    
    # Calcular Supertrend
    for i in range(period, len(df)):
        if i == period:
            supertrend.iloc[i] = basic_upperband.iloc[i]
            direction.iloc[i] = -1
        else:
            # Actualizar bandas
            if df['close'].iloc[i] > supertrend.iloc[i-1]:
                supertrend.iloc[i] = max(basic_lowerband.iloc[i], supertrend.iloc[i-1])
                direction.iloc[i] = 1
            else:
                supertrend.iloc[i] = min(basic_upperband.iloc[i], supertrend.iloc[i-1])
                direction.iloc[i] = -1
    
    return supertrend, direction


def identify_market_regime(df, window=50):
    """
    Identifica el régimen de mercado (Alcista, Bajista, Lateral).
    
    Args:
        df: DataFrame con datos
        window: Ventana para análisis
        
    Returns:
        Series: Régimen de mercado
    """
    # Calcular tendencia usando medias móviles
    sma_short = ta.trend.sma_indicator(df['close'], window=window//2)
    sma_long = ta.trend.sma_indicator(df['close'], window=window)
    
    # Calcular volatilidad
    returns = df['close'].pct_change()
    volatility = returns.rolling(window=window).std()
    avg_volatility = volatility.rolling(window=window*2).mean()
    
    regime = pd.Series(index=df.index, dtype='object')
    
    for i in range(window, len(df)):
        # Tendencia alcista
        if sma_short.iloc[i] > sma_long.iloc[i] * 1.02:
            regime.iloc[i] = 'ALCISTA'
        # Tendencia bajista
        elif sma_short.iloc[i] < sma_long.iloc[i] * 0.98:
            regime.iloc[i] = 'BAJISTA'
        # Lateral
        else:
            regime.iloc[i] = 'LATERAL'
    
    return regime


def calculate_fibonacci_levels(df, lookback=100):
    """
    Calcula niveles de Fibonacci basados en máximos y mínimos recientes.
    
    Args:
        df: DataFrame con datos
        lookback: Períodos para calcular máx/mín
        
    Returns:
        dict: Niveles de Fibonacci
    """
    recent_data = df.tail(lookback)
    high = recent_data['high'].max()
    low = recent_data['low'].min()
    diff = high - low
    
    levels = {
        '0': low,
        '236': low + (diff * 0.236),
        '382': low + (diff * 0.382),
        '500': low + (diff * 0.500),
        '618': low + (diff * 0.618),
        '786': low + (diff * 0.786),
        '100': high
    }
    
    return levels


def get_trend_strength(df):
    """
    Evalúa la fuerza de la tendencia actual.
    
    Args:
        df: DataFrame con indicadores
        
    Returns:
        dict: Información de fuerza de tendencia
    """
    current_adx = df['adx'].iloc[-1] if 'adx' in df.columns else 0
    current_regime = df['market_regime'].iloc[-1] if 'market_regime' in df.columns else 'LATERAL'
    
    # Clasificar fuerza
    if current_adx > 50:
        strength = 'MUY FUERTE'
        confidence = 'ALTA'
    elif current_adx > 25:
        strength = 'FUERTE'
        confidence = 'MEDIA-ALTA'
    elif current_adx > 15:
        strength = 'MODERADA'
        confidence = 'MEDIA'
    else:
        strength = 'DÉBIL'
        confidence = 'BAJA'
    
    return {
        'adx': current_adx,
        'strength': strength,
        'regime': current_regime,
        'confidence': confidence,
        'description': f"Tendencia {strength} ({current_regime})"
    }


def analyze_volume(df):
    """
    Analiza el volumen de trading.
    
    Args:
        df: DataFrame con datos de volumen
        
    Returns:
        dict: Análisis de volumen
    """
    current_volume = df['volume'].iloc[-1]
    avg_volume = df['volume_trend'].iloc[-1] if 'volume_trend' in df.columns else df['volume'].mean()
    volume_ratio = current_volume / avg_volume if avg_volume > 0 else 1
    
    if volume_ratio > 2.0:
        analysis = 'VOLUMEN EXCEPCIONAL - Movimiento importante'
        signal = 'FUERTE'
    elif volume_ratio > 1.5:
        analysis = 'VOLUMEN ALTO - Interés significativo'
        signal = 'MODERADO'
    elif volume_ratio > 0.8:
        analysis = 'VOLUMEN NORMAL - Actividad regular'
        signal = 'NEUTRAL'
    else:
        analysis = 'VOLUMEN BAJO - Poca convicción'
        signal = 'DÉBIL'
    
    return {
        'current_volume': current_volume,
        'average_volume': avg_volume,
        'ratio': volume_ratio,
        'analysis': analysis,
        'signal': signal
    }


def detect_divergences(df):
    """
    Detecta divergencias entre precio e indicadores (señales potentes).
    
    Args:
        df: DataFrame con precio e indicadores
        
    Returns:
        list: Lista de divergencias detectadas
    """
    divergences = []
    
    # Verificar que hay suficientes datos
    if len(df) < 50:
        return divergences
    
    recent = df.tail(20)
    
    # Divergencia RSI
    if 'rsi' in df.columns:
        price_trend = recent['close'].iloc[-1] > recent['close'].iloc[0]
        rsi_trend = recent['rsi'].iloc[-1] > recent['rsi'].iloc[0]
        
        if price_trend and not rsi_trend:
            divergences.append({
                'type': 'DIVERGENCIA BAJISTA',
                'indicator': 'RSI',
                'description': 'Precio sube pero RSI baja - posible reversión bajista',
                'strength': 'ALTA'
            })
        elif not price_trend and rsi_trend:
            divergences.append({
                'type': 'DIVERGENCIA ALCISTA',
                'indicator': 'RSI',
                'description': 'Precio baja pero RSI sube - posible reversión alcista',
                'strength': 'ALTA'
            })
    
    # Divergencia MACD
    if 'macd' in df.columns:
        price_trend = recent['close'].iloc[-1] > recent['close'].iloc[0]
        macd_trend = recent['macd'].iloc[-1] > recent['macd'].iloc[0]
        
        if price_trend and not macd_trend:
            divergences.append({
                'type': 'DIVERGENCIA BAJISTA',
                'indicator': 'MACD',
                'description': 'Precio sube pero MACD baja - pérdida de momentum',
                'strength': 'MEDIA'
            })
        elif not price_trend and macd_trend:
            divergences.append({
                'type': 'DIVERGENCIA ALCISTA',
                'indicator': 'MACD',
                'description': 'Precio baja pero MACD sube - ganancia de momentum',
                'strength': 'MEDIA'
            })
    
    return divergences

