"""Backtesting module for strategy validation"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta


def backtest_strategy(df, initial_capital=10000, risk_per_trade=0.02):
    """
    Realiza backtesting de la estrategia.
    
    Args:
        df: DataFrame con señales generadas
        initial_capital: Capital inicial
        risk_per_trade: Riesgo por trade (0.02 = 2%)
        
    Returns:
        dict: Resultados del backtest
    """
    if 'signal' not in df.columns:
        raise ValueError("DataFrame debe tener columna 'signal'")
    
    capital = initial_capital
    position = 0  # 0 = sin posición, 1 = long, -1 = short
    entry_price = 0
    trades = []
    equity_curve = [initial_capital]
    
    for i in range(1, len(df)):
        current_row = df.iloc[i]
        prev_row = df.iloc[i-1]
        
        current_price = current_row['close']
        current_signal = current_row['signal']
        atr = current_row['atr'] if 'atr' in df.columns else current_price * 0.02
        
        # Gestión de posición existente
        if position != 0:
            # Calcular P&L actual
            if position == 1:  # Long
                pnl_pct = (current_price - entry_price) / entry_price
            else:  # Short
                pnl_pct = (entry_price - current_price) / entry_price
            
            # Stop-loss (2% del capital)
            if pnl_pct <= -risk_per_trade:
                # Stop-loss hit
                capital *= (1 + pnl_pct)
                trades.append({
                    'entry_date': entry_date,
                    'exit_date': current_row['date'],
                    'entry_price': entry_price,
                    'exit_price': current_price,
                    'direction': 'LONG' if position == 1 else 'SHORT',
                    'pnl': capital * pnl_pct,
                    'pnl_pct': pnl_pct * 100,
                    'exit_reason': 'STOP_LOSS'
                })
                position = 0
            
            # Take-profit (4% = 2:1 R:R)
            elif pnl_pct >= risk_per_trade * 2:
                # Take-profit hit
                capital *= (1 + pnl_pct)
                trades.append({
                    'entry_date': entry_date,
                    'exit_date': current_row['date'],
                    'entry_price': entry_price,
                    'exit_price': current_price,
                    'direction': 'LONG' if position == 1 else 'SHORT',
                    'pnl': capital * pnl_pct,
                    'pnl_pct': pnl_pct * 100,
                    'exit_reason': 'TAKE_PROFIT'
                })
                position = 0
            
            # Señal opuesta
            elif (position == 1 and current_signal in ['SELL', 'STRONG_SELL']) or \
                 (position == -1 and current_signal in ['BUY', 'STRONG_BUY']):
                capital *= (1 + pnl_pct)
                trades.append({
                    'entry_date': entry_date,
                    'exit_date': current_row['date'],
                    'entry_price': entry_price,
                    'exit_price': current_price,
                    'direction': 'LONG' if position == 1 else 'SHORT',
                    'pnl': capital * pnl_pct,
                    'pnl_pct': pnl_pct * 100,
                    'exit_reason': 'SIGNAL_REVERSAL'
                })
                position = 0
        
        # Buscar nueva entrada
        if position == 0:
            if current_signal in ['STRONG_BUY', 'BUY']:
                position = 1
                entry_price = current_price
                entry_date = current_row['date']
            elif current_signal in ['STRONG_SELL', 'SELL']:
                position = -1
                entry_price = current_price
                entry_date = current_row['date']
        
        # Actualizar equity curve
        if position != 0:
            if position == 1:
                unrealized_pnl = (current_price - entry_price) / entry_price
            else:
                unrealized_pnl = (entry_price - current_price) / entry_price
            equity_curve.append(capital * (1 + unrealized_pnl))
        else:
            equity_curve.append(capital)
    
    # Calcular métricas
    metrics = calculate_backtest_metrics(trades, initial_capital, capital, equity_curve)
    
    return {
        'trades': trades,
        'metrics': metrics,
        'equity_curve': equity_curve,
        'final_capital': capital
    }


def calculate_backtest_metrics(trades, initial_capital, final_capital, equity_curve):
    """
    Calcula métricas de performance del backtest.
    
    Args:
        trades: Lista de trades
        initial_capital: Capital inicial
        final_capital: Capital final
        equity_curve: Curva de equity
        
    Returns:
        dict: Métricas de performance
    """
    if not trades:
        return {
            'total_trades': 0,
            'win_rate': 0,
            'profit_factor': 0,
            'total_return': 0,
            'avg_win': 0,
            'avg_loss': 0,
            'max_drawdown': 0
        }
    
    df_trades = pd.DataFrame(trades)
    
    # Trades ganadores y perdedores
    winning_trades = df_trades[df_trades['pnl'] > 0]
    losing_trades = df_trades[df_trades['pnl'] < 0]
    
    # Win Rate
    win_rate = (len(winning_trades) / len(trades)) * 100 if len(trades) > 0 else 0
    
    # Profit Factor
    total_wins = winning_trades['pnl'].sum() if len(winning_trades) > 0 else 0
    total_losses = abs(losing_trades['pnl'].sum()) if len(losing_trades) > 0 else 0
    profit_factor = total_wins / total_losses if total_losses > 0 else 0
    
    # Retorno total
    total_return = ((final_capital - initial_capital) / initial_capital) * 100
    
    # Promedio de ganancias y pérdidas
    avg_win = winning_trades['pnl_pct'].mean() if len(winning_trades) > 0 else 0
    avg_loss = losing_trades['pnl_pct'].mean() if len(losing_trades) > 0 else 0
    
    # Maximum Drawdown
    max_drawdown = calculate_max_drawdown(equity_curve)
    
    # Sharpe Ratio (simplificado)
    returns = df_trades['pnl_pct'].values / 100
    sharpe_ratio = (returns.mean() / returns.std()) * np.sqrt(252) if len(returns) > 0 and returns.std() > 0 else 0
    
    # Expectancy
    expectancy = (win_rate/100 * avg_win) + ((1 - win_rate/100) * avg_loss)
    
    return {
        'total_trades': len(trades),
        'winning_trades': len(winning_trades),
        'losing_trades': len(losing_trades),
        'win_rate': win_rate,
        'profit_factor': profit_factor,
        'total_return': total_return,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'max_drawdown': max_drawdown,
        'sharpe_ratio': sharpe_ratio,
        'expectancy': expectancy,
        'total_profit': total_wins,
        'total_loss': total_losses
    }


def calculate_max_drawdown(equity_curve):
    """
    Calcula el maximum drawdown.
    
    Args:
        equity_curve: Lista de valores de equity
        
    Returns:
        float: Maximum drawdown en porcentaje
    """
    if not equity_curve or len(equity_curve) < 2:
        return 0
    
    equity_array = np.array(equity_curve)
    running_max = np.maximum.accumulate(equity_array)
    drawdown = (equity_array - running_max) / running_max * 100
    
    return abs(drawdown.min())


def analyze_trade_distribution(trades):
    """
    Analiza la distribución de trades.
    
    Args:
        trades: Lista de trades
        
    Returns:
        dict: Análisis de distribución
    """
    if not trades:
        return {}
    
    df = pd.DataFrame(trades)
    
    # Mejor y peor trade
    best_trade = df.loc[df['pnl'].idxmax()] if len(df) > 0 else None
    worst_trade = df.loc[df['pnl'].idxmin()] if len(df) > 0 else None
    
    # Rachas
    df['win'] = df['pnl'] > 0
    df['streak'] = (df['win'] != df['win'].shift()).cumsum()
    win_streaks = df[df['win']].groupby('streak').size()
    loss_streaks = df[~df['win']].groupby('streak').size()
    
    max_win_streak = win_streaks.max() if len(win_streaks) > 0 else 0
    max_loss_streak = loss_streaks.max() if len(loss_streaks) > 0 else 0
    
    return {
        'best_trade_pnl': best_trade['pnl'] if best_trade is not None else 0,
        'worst_trade_pnl': worst_trade['pnl'] if worst_trade is not None else 0,
        'max_win_streak': max_win_streak,
        'max_loss_streak': max_loss_streak,
        'avg_trade_duration': None  # Implementar si necesario
    }

