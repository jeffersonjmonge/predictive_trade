"""Data loader module for financial data"""

import pandas as pd
import yfinance as yf
import ccxt
from datetime import datetime


def load_data(ticker, start_date, end_date):
    """
    Carga datos históricos (OHLCV) de un activo financiero.
    
    Args:
        ticker (str): Símbolo del activo (ej. 'AAPL' o 'BTC/USDT')
        start_date (datetime): Fecha de inicio
        end_date (datetime): Fecha de fin
        
    Returns:
        pd.DataFrame: DataFrame con datos OHLCV (Open, High, Low, Close, Volume)
    """
    try:
        # Detectar si es criptomoneda (contiene '/')
        if '/' in ticker:
            return _load_crypto_data(ticker, start_date, end_date)
        else:
            return _load_stock_data(ticker, start_date, end_date)
    except Exception as e:
        raise Exception(f"Error al cargar datos para {ticker}: {str(e)}")


def _load_stock_data(ticker, start_date, end_date):
    """
    Carga datos de acciones usando yfinance.
    
    Args:
        ticker (str): Símbolo de la acción (ej. 'AAPL')
        start_date (datetime): Fecha de inicio
        end_date (datetime): Fecha de fin
        
    Returns:
        pd.DataFrame: DataFrame con datos OHLCV
    """
    # Descargar datos con yfinance
    df = yf.download(ticker, start=start_date, end=end_date, progress=False)
    
    if df.empty:
        raise ValueError(f"No se encontraron datos para el ticker {ticker}")
    
    # Aplanar MultiIndex si existe (yfinance a veces devuelve MultiIndex)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    
    # Asegurar que las columnas tienen el formato estándar
    df.columns = df.columns.str.lower()
    df = df.rename(columns={
        'adj close': 'adj_close'
    })
    
    # Resetear el índice para tener la fecha como columna
    df = df.reset_index()
    
    # Asegurar que la columna de fecha se llama 'date'
    if 'Date' in df.columns:
        df = df.rename(columns={'Date': 'date'})
    elif 'index' in df.columns:
        df = df.rename(columns={'index': 'date'})
    
    return df


def _load_crypto_data(ticker, start_date, end_date):
    """
    Carga datos de criptomonedas usando ccxt (Binance).
    
    Args:
        ticker (str): Par de trading (ej. 'BTC/USDT')
        start_date (datetime): Fecha de inicio
        end_date (datetime): Fecha de fin
        
    Returns:
        pd.DataFrame: DataFrame con datos OHLCV
    """
    # Inicializar exchange de Binance
    exchange = ccxt.binance({
        'enableRateLimit': True,
    })
    
    # Convertir fechas a timestamps en milisegundos
    since = int(start_date.timestamp() * 1000)
    end_timestamp = int(end_date.timestamp() * 1000)
    
    # Descargar datos en timeframe diario
    all_ohlcv = []
    
    while since < end_timestamp:
        ohlcv = exchange.fetch_ohlcv(ticker, '1d', since=since, limit=1000)
        if not ohlcv:
            break
        all_ohlcv.extend(ohlcv)
        since = ohlcv[-1][0] + 86400000  # Añadir 1 día en ms
    
    if not all_ohlcv:
        raise ValueError(f"No se encontraron datos para el ticker {ticker}")
    
    # Convertir a DataFrame
    df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['date'] = pd.to_datetime(df['timestamp'], unit='ms')
    df = df.drop('timestamp', axis=1)
    
    # Filtrar por rango de fechas
    df = df[(df['date'] >= start_date) & (df['date'] <= end_date)]
    
    return df


def get_latest_price(ticker):
    """
    Obtiene el precio actual del activo.
    
    Args:
        ticker (str): Símbolo del activo
        
    Returns:
        float: Precio actual
    """
    try:
        if '/' in ticker:
            # Criptomoneda
            exchange = ccxt.binance()
            ticker_data = exchange.fetch_ticker(ticker)
            return ticker_data['last']
        else:
            # Acción
            stock = yf.Ticker(ticker)
            data = stock.history(period='1d')
            if not data.empty:
                return data['Close'].iloc[-1]
            return None
    except Exception as e:
        raise Exception(f"Error al obtener precio actual: {str(e)}")

