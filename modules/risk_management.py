"""Risk management and position sizing"""

import pandas as pd
import numpy as np


def calculate_stop_loss(entry_price, atr, risk_multiplier=2.0, direction='long'):
    """
    Calcula el stop-loss basado en ATR (Average True Range).
    
    Args:
        entry_price (float): Precio de entrada
        atr (float): Average True Range actual
        risk_multiplier (float): Multiplicador de ATR (default 2.0)
        direction (str): 'long' o 'short'
        
    Returns:
        float: Precio de stop-loss
    """
    if direction == 'long':
        stop_loss = entry_price - (atr * risk_multiplier)
    else:  # short
        stop_loss = entry_price + (atr * risk_multiplier)
    
    return stop_loss


def calculate_take_profit(entry_price, stop_loss, risk_reward_ratio=2.0, direction='long'):
    """
    Calcula take-profit basado en risk/reward ratio.
    
    Args:
        entry_price (float): Precio de entrada
        stop_loss (float): Precio de stop-loss
        risk_reward_ratio (float): Ratio riesgo/recompensa (default 2.0 = ganar 2x lo arriesgado)
        direction (str): 'long' o 'short'
        
    Returns:
        float: Precio de take-profit
    """
    risk = abs(entry_price - stop_loss)
    reward = risk * risk_reward_ratio
    
    if direction == 'long':
        take_profit = entry_price + reward
    else:  # short
        take_profit = entry_price - reward
    
    return take_profit


def calculate_position_size(account_balance, risk_per_trade, entry_price, stop_loss):
    """
    Calcula el tamaño de posición basado en riesgo máximo por trade.
    
    Args:
        account_balance (float): Balance total de la cuenta
        risk_per_trade (float): Porcentaje de riesgo por trade (ej. 0.02 = 2%)
        entry_price (float): Precio de entrada
        stop_loss (float): Precio de stop-loss
        
    Returns:
        dict: Información de posición
    """
    # Dinero a arriesgar en este trade
    risk_amount = account_balance * risk_per_trade
    
    # Distancia hasta stop-loss
    price_risk = abs(entry_price - stop_loss)
    
    # Porcentaje de riesgo por unidad
    risk_per_unit = price_risk / entry_price
    
    # Número de unidades/acciones a comprar
    position_size = risk_amount / price_risk
    
    # Costo total de la posición
    position_cost = position_size * entry_price
    
    return {
        'position_size': position_size,
        'position_cost': position_cost,
        'risk_amount': risk_amount,
        'risk_percentage': risk_per_trade * 100,
        'max_loss': risk_amount
    }


def calculate_entry_exit_levels(df, signal, current_price, atr):
    """
    Calcula niveles de entrada, stop-loss y take-profit.
    
    Args:
        df (pd.DataFrame): DataFrame con datos e indicadores
        signal (str): Señal actual (BUY, SELL, HOLD)
        current_price (float): Precio actual
        atr (float): Average True Range
        
    Returns:
        dict: Niveles de trading
    """
    levels = {
        'entry_price': current_price,
        'stop_loss': None,
        'take_profit_1': None,  # Primer objetivo (1:1.5)
        'take_profit_2': None,  # Segundo objetivo (1:2)
        'take_profit_3': None,  # Tercer objetivo (1:3)
        'direction': None,
        'risk_reward_1': 1.5,
        'risk_reward_2': 2.0,
        'risk_reward_3': 3.0
    }
    
    if signal in ['BUY', 'STRONG_BUY']:
        levels['direction'] = 'long'
        levels['stop_loss'] = calculate_stop_loss(current_price, atr, 2.0, 'long')
        levels['take_profit_1'] = calculate_take_profit(current_price, levels['stop_loss'], 1.5, 'long')
        levels['take_profit_2'] = calculate_take_profit(current_price, levels['stop_loss'], 2.0, 'long')
        levels['take_profit_3'] = calculate_take_profit(current_price, levels['stop_loss'], 3.0, 'long')
        
    elif signal in ['SELL', 'STRONG_SELL']:
        levels['direction'] = 'short'
        levels['stop_loss'] = calculate_stop_loss(current_price, atr, 2.0, 'short')
        levels['take_profit_1'] = calculate_take_profit(current_price, levels['stop_loss'], 1.5, 'short')
        levels['take_profit_2'] = calculate_take_profit(current_price, levels['stop_loss'], 2.0, 'short')
        levels['take_profit_3'] = calculate_take_profit(current_price, levels['stop_loss'], 3.0, 'short')
    
    return levels


def calculate_support_resistance(df, lookback=50):
    """
    Calcula niveles de soporte y resistencia.
    
    Args:
        df (pd.DataFrame): DataFrame con datos OHLC
        lookback (int): Número de períodos a analizar
        
    Returns:
        dict: Niveles de soporte y resistencia
    """
    recent_data = df.tail(lookback)
    
    # Encontrar máximos y mínimos locales
    highs = recent_data['high'].values
    lows = recent_data['low'].values
    
    # Niveles de resistencia (máximos significativos)
    resistance_levels = []
    for i in range(1, len(highs) - 1):
        if highs[i] > highs[i-1] and highs[i] > highs[i+1]:
            resistance_levels.append(highs[i])
    
    # Niveles de soporte (mínimos significativos)
    support_levels = []
    for i in range(1, len(lows) - 1):
        if lows[i] < lows[i-1] and lows[i] < lows[i+1]:
            support_levels.append(lows[i])
    
    # Ordenar y tomar los más relevantes
    resistance_levels = sorted(resistance_levels, reverse=True)[:3]
    support_levels = sorted(support_levels)[:3]
    
    return {
        'resistance': resistance_levels,
        'support': support_levels
    }


def calculate_risk_metrics(entry_price, stop_loss, take_profit, win_rate=0.6):
    """
    Calcula métricas de riesgo para un trade.
    
    Args:
        entry_price (float): Precio de entrada
        stop_loss (float): Stop-loss
        take_profit (float): Take-profit
        win_rate (float): Tasa de acierto estimada (0.6 = 60%)
        
    Returns:
        dict: Métricas de riesgo
    """
    risk = abs(entry_price - stop_loss)
    reward = abs(take_profit - entry_price)
    
    risk_reward_ratio = reward / risk if risk > 0 else 0
    
    # Expectancy: ganancia esperada por trade
    expectancy = (win_rate * reward) - ((1 - win_rate) * risk)
    expectancy_percent = (expectancy / entry_price) * 100
    
    return {
        'risk': risk,
        'reward': reward,
        'risk_reward_ratio': risk_reward_ratio,
        'expectancy': expectancy,
        'expectancy_percent': expectancy_percent,
        'risk_percent': (risk / entry_price) * 100,
        'reward_percent': (reward / entry_price) * 100
    }


def should_enter_trade(signal, risk_reward_ratio, current_rsi, trend_strength, min_rr=1.5):
    """
    Determina si se debe entrar en un trade basado en múltiples factores.
    
    Args:
        signal (str): Señal actual
        risk_reward_ratio (float): Ratio riesgo/recompensa
        current_rsi (float): RSI actual
        trend_strength (float): Fuerza de la tendencia
        min_rr (float): Ratio mínimo requerido
        
    Returns:
        dict: Decisión y razón
    """
    reasons = []
    should_enter = False
    
    # Verificar señal
    if signal in ['STRONG_BUY', 'STRONG_SELL']:
        reasons.append("✅ Señal FUERTE de confluencia")
        should_enter = True
    elif signal in ['BUY', 'SELL']:
        reasons.append("⚠️ Señal moderada - requiere confirmación")
        should_enter = True
    else:
        reasons.append("❌ Sin señal clara - NO operar")
        return {
            'should_enter': False,
            'confidence': 'BAJA',
            'reasons': reasons
        }
    
    # Verificar risk/reward
    if risk_reward_ratio >= min_rr:
        reasons.append(f"✅ R:R favorable ({risk_reward_ratio:.2f}:1)")
    else:
        reasons.append(f"❌ R:R desfavorable ({risk_reward_ratio:.2f}:1 < {min_rr}:1)")
        should_enter = False
    
    # Verificar RSI
    if signal in ['BUY', 'STRONG_BUY']:
        if current_rsi < 70:
            reasons.append(f"✅ RSI favorable ({current_rsi:.1f})")
        else:
            reasons.append(f"⚠️ RSI sobrecomprado ({current_rsi:.1f})")
            should_enter = False
    elif signal in ['SELL', 'STRONG_SELL']:
        if current_rsi > 30:
            reasons.append(f"✅ RSI favorable ({current_rsi:.1f})")
        else:
            reasons.append(f"⚠️ RSI sobrevendido ({current_rsi:.1f})")
            should_enter = False
    
    # Determinar nivel de confianza
    if signal in ['STRONG_BUY', 'STRONG_SELL'] and risk_reward_ratio >= 2.0:
        confidence = 'ALTA'
    elif should_enter and risk_reward_ratio >= min_rr:
        confidence = 'MEDIA'
    else:
        confidence = 'BAJA'
    
    return {
        'should_enter': should_enter,
        'confidence': confidence,
        'reasons': reasons
    }


def generate_trading_plan(df, signal, current_price, account_balance=10000, risk_per_trade=0.02):
    """
    Genera un plan de trading completo.
    
    Args:
        df (pd.DataFrame): DataFrame con datos e indicadores
        signal (str): Señal actual
        current_price (float): Precio actual
        account_balance (float): Balance de cuenta
        risk_per_trade (float): Riesgo por trade (0.02 = 2%)
        
    Returns:
        dict: Plan de trading completo
    """
    # Obtener ATR
    atr = df['atr'].iloc[-1] if 'atr' in df.columns else current_price * 0.02
    
    # Calcular niveles
    levels = calculate_entry_exit_levels(df, signal, current_price, atr)
    
    if levels['stop_loss'] is None:
        return {
            'action': 'HOLD',
            'reason': 'Sin señal clara de trading'
        }
    
    # Calcular métricas de riesgo
    risk_metrics = calculate_risk_metrics(
        levels['entry_price'],
        levels['stop_loss'],
        levels['take_profit_2'],  # Usar objetivo principal
        win_rate=0.6
    )
    
    # Obtener RSI
    current_rsi = df['rsi'].iloc[-1] if 'rsi' in df.columns else 50
    
    # Decidir si entrar
    decision = should_enter_trade(
        signal,
        risk_metrics['risk_reward_ratio'],
        current_rsi,
        trend_strength=1.0
    )
    
    # Calcular tamaño de posición
    position = calculate_position_size(
        account_balance,
        risk_per_trade,
        levels['entry_price'],
        levels['stop_loss']
    )
    
    # Niveles de soporte/resistencia
    sr_levels = calculate_support_resistance(df)
    
    return {
        'action': 'ENTER' if decision['should_enter'] else 'WAIT',
        'direction': levels['direction'],
        'confidence': decision['confidence'],
        'reasons': decision['reasons'],
        'levels': levels,
        'risk_metrics': risk_metrics,
        'position': position,
        'support_resistance': sr_levels,
        'recommendation': _generate_recommendation_text(
            signal,
            levels,
            risk_metrics,
            position,
            decision
        )
    }


def _generate_recommendation_text(signal, levels, risk_metrics, position, decision):
    """Genera texto de recomendación."""
    if not decision['should_enter']:
        return "⚠️ NO ENTRAR - Condiciones no favorables"
    
    direction_text = "COMPRAR" if levels['direction'] == 'long' else "VENDER"
    
    recommendation = f"""
    🎯 **RECOMENDACIÓN: {direction_text}**
    
    📊 **Niveles de Trading:**
    • Entrada: ${levels['entry_price']:.2f}
    • Stop-Loss: ${levels['stop_loss']:.2f} ({risk_metrics['risk_percent']:.2f}% riesgo)
    • Take-Profit 1: ${levels['take_profit_1']:.2f} (1.5:1)
    • Take-Profit 2: ${levels['take_profit_2']:.2f} (2:1) ⭐ Principal
    • Take-Profit 3: ${levels['take_profit_3']:.2f} (3:1)
    
    💰 **Gestión de Posición:**
    • Tamaño: {position['position_size']:.2f} unidades
    • Costo: ${position['position_cost']:.2f}
    • Riesgo: ${position['risk_amount']:.2f} ({position['risk_percentage']:.1f}%)
    • Ganancia potencial: ${risk_metrics['reward']:.2f} ({risk_metrics['reward_percent']:.2f}%)
    
    📈 **Métricas:**
    • Risk/Reward: {risk_metrics['risk_reward_ratio']:.2f}:1
    • Expectativa: ${risk_metrics['expectancy']:.2f} ({risk_metrics['expectancy_percent']:.2f}%)
    • Confianza: {decision['confidence']}
    
    ⚡ **Plan de Ejecución:**
    1. Entrar en: ${levels['entry_price']:.2f}
    2. Stop-Loss obligatorio en: ${levels['stop_loss']:.2f}
    3. Tomar 30% de ganancias en TP1
    4. Tomar 40% de ganancias en TP2
    5. Dejar 30% correr hasta TP3 con trailing stop
    """
    
    return recommendation

