"""Trade journal for tracking performance"""

import pandas as pd
import json
from datetime import datetime
import os


class TradeJournal:
    """Clase para gestionar el journal de trades."""
    
    def __init__(self, journal_file='trade_journal.json'):
        """
        Inicializa el trade journal.
        
        Args:
            journal_file: Archivo donde se guardan los trades
        """
        self.journal_file = journal_file
        self.trades = self.load_journal()
    
    def load_journal(self):
        """Carga el journal desde archivo."""
        if os.path.exists(self.journal_file):
            try:
                with open(self.journal_file, 'r') as f:
                    return json.load(f)
            except:
                return []
        return []
    
    def save_journal(self):
        """Guarda el journal a archivo."""
        try:
            with open(self.journal_file, 'w') as f:
                json.dump(self.trades, f, indent=2)
            return True
        except Exception as e:
            print(f"Error guardando journal: {e}")
            return False
    
    def add_trade(self, ticker, signal, entry_price, stop_loss, take_profit, 
                  position_size, risk_amount, confidence, notes=''):
        """
        Añade un nuevo trade al journal.
        
        Args:
            ticker: Símbolo del activo
            signal: Señal que generó el trade
            entry_price: Precio de entrada
            stop_loss: Stop-loss
            take_profit: Take-profit
            position_size: Tamaño de posición
            risk_amount: Cantidad arriesgada
            confidence: Nivel de confianza
            notes: Notas adicionales
        """
        trade = {
            'id': len(self.trades) + 1,
            'timestamp': datetime.now().isoformat(),
            'ticker': ticker,
            'signal': signal,
            'entry_price': entry_price,
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'position_size': position_size,
            'risk_amount': risk_amount,
            'confidence': confidence,
            'notes': notes,
            'status': 'OPEN',
            'exit_price': None,
            'exit_date': None,
            'pnl': None,
            'pnl_pct': None
        }
        
        self.trades.append(trade)
        self.save_journal()
        return trade['id']
    
    def close_trade(self, trade_id, exit_price, exit_reason):
        """
        Cierra un trade y calcula P&L.
        
        Args:
            trade_id: ID del trade
            exit_price: Precio de salida
            exit_reason: Razón de salida
        """
        for trade in self.trades:
            if trade['id'] == trade_id:
                trade['status'] = 'CLOSED'
                trade['exit_price'] = exit_price
                trade['exit_date'] = datetime.now().isoformat()
                trade['exit_reason'] = exit_reason
                
                # Calcular P&L
                entry = trade['entry_price']
                size = trade['position_size']
                
                if trade['signal'] in ['BUY', 'STRONG_BUY']:
                    pnl = (exit_price - entry) * size
                    pnl_pct = ((exit_price - entry) / entry) * 100
                else:  # SELL/SHORT
                    pnl = (entry - exit_price) * size
                    pnl_pct = ((entry - exit_price) / entry) * 100
                
                trade['pnl'] = pnl
                trade['pnl_pct'] = pnl_pct
                
                self.save_journal()
                return True
        
        return False
    
    def get_statistics(self):
        """
        Calcula estadísticas del journal.
        
        Returns:
            dict: Estadísticas de trading
        """
        closed_trades = [t for t in self.trades if t['status'] == 'CLOSED' and t['pnl'] is not None]
        
        if not closed_trades:
            return {
                'total_trades': 0,
                'open_trades': len([t for t in self.trades if t['status'] == 'OPEN']),
                'message': 'Sin trades cerrados aún'
            }
        
        df = pd.DataFrame(closed_trades)
        
        winning_trades = df[df['pnl'] > 0]
        losing_trades = df[df['pnl'] < 0]
        
        total_pnl = df['pnl'].sum()
        win_rate = (len(winning_trades) / len(df)) * 100
        
        profit_factor = (winning_trades['pnl'].sum() / abs(losing_trades['pnl'].sum())) \
                       if len(losing_trades) > 0 and losing_trades['pnl'].sum() != 0 else 0
        
        return {
            'total_trades': len(df),
            'open_trades': len([t for t in self.trades if t['status'] == 'OPEN']),
            'winning_trades': len(winning_trades),
            'losing_trades': len(losing_trades),
            'win_rate': win_rate,
            'total_pnl': total_pnl,
            'avg_win': winning_trades['pnl'].mean() if len(winning_trades) > 0 else 0,
            'avg_loss': losing_trades['pnl'].mean() if len(losing_trades) > 0 else 0,
            'profit_factor': profit_factor,
            'best_trade': df['pnl'].max(),
            'worst_trade': df['pnl'].min(),
            'avg_pnl_pct': df['pnl_pct'].mean()
        }
    
    def get_recent_trades(self, n=10):
        """Obtiene los N trades más recientes."""
        return sorted(self.trades, key=lambda x: x['timestamp'], reverse=True)[:n]

