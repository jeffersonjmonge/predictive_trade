"""News and sentiment analysis"""

import requests
from datetime import datetime, timedelta
import json


def get_news_sentiment(ticker, api_key=None):
    """
    Obtiene noticias y análisis de sentimiento.
    
    Args:
        ticker: Símbolo del activo
        api_key: API key para servicio de noticias
        
    Returns:
        dict: Noticias y sentiment score
    """
    # Si no hay API key, retornar datos simulados para demo
    if not api_key:
        return get_mock_sentiment(ticker)
    
    try:
        # Usando Alpha Vantage News Sentiment API (gratis con límites)
        url = f"https://www.alphavantage.co/query"
        params = {
            'function': 'NEWS_SENTIMENT',
            'tickers': ticker,
            'apikey': api_key,
            'sort': 'LATEST',
            'limit': 10
        }
        
        response = requests.get(url, params=params, timeout=10)
        data = response.json()
        
        if 'feed' not in data:
            return get_mock_sentiment(ticker)
        
        return analyze_news_data(data['feed'], ticker)
    
    except Exception as e:
        print(f"Error obteniendo noticias: {e}")
        return get_mock_sentiment(ticker)


def analyze_news_data(news_feed, ticker):
    """
    Analiza datos de noticias y calcula sentiment.
    
    Args:
        news_feed: Feed de noticias de la API
        ticker: Símbolo del activo
        
    Returns:
        dict: Análisis de sentiment
    """
    if not news_feed:
        return get_mock_sentiment(ticker)
    
    sentiment_scores = []
    relevant_news = []
    
    for article in news_feed[:10]:  # Últimas 10 noticias
        # Buscar sentiment específico del ticker
        ticker_sentiment = None
        if 'ticker_sentiment' in article:
            for ts in article['ticker_sentiment']:
                if ts.get('ticker') == ticker:
                    ticker_sentiment = float(ts.get('ticker_sentiment_score', 0))
                    break
        
        if ticker_sentiment is not None:
            sentiment_scores.append(ticker_sentiment)
            relevant_news.append({
                'title': article.get('title', ''),
                'summary': article.get('summary', '')[:200],
                'sentiment': ticker_sentiment,
                'url': article.get('url', ''),
                'time': article.get('time_published', '')
            })
    
    # Calcular sentiment promedio
    avg_sentiment = sum(sentiment_scores) / len(sentiment_scores) if sentiment_scores else 0
    
    # Clasificar sentiment
    if avg_sentiment > 0.15:
        sentiment_label = 'MUY POSITIVO'
        emoji = '🟢🟢'
    elif avg_sentiment > 0.05:
        sentiment_label = 'POSITIVO'
        emoji = '🟢'
    elif avg_sentiment > -0.05:
        sentiment_label = 'NEUTRAL'
        emoji = '⚪'
    elif avg_sentiment > -0.15:
        sentiment_label = 'NEGATIVO'
        emoji = '🔴'
    else:
        sentiment_label = 'MUY NEGATIVO'
        emoji = '🔴🔴'
    
    return {
        'sentiment_score': avg_sentiment,
        'sentiment_label': sentiment_label,
        'emoji': emoji,
        'news_count': len(relevant_news),
        'recent_news': relevant_news[:5],
        'recommendation': get_sentiment_recommendation(avg_sentiment)
    }


def get_mock_sentiment(ticker):
    """
    Retorna sentiment simulado para demo (cuando no hay API key).
    
    Args:
        ticker: Símbolo del activo
        
    Returns:
        dict: Sentiment simulado
    """
    # Generar sentiment aleatorio pero consistente para el ticker
    import hashlib
    hash_val = int(hashlib.md5(ticker.encode()).hexdigest(), 16)
    sentiment = ((hash_val % 100) - 50) / 100  # Entre -0.5 y 0.5
    
    if sentiment > 0.15:
        label, emoji = 'POSITIVO', '🟢'
    elif sentiment < -0.15:
        label, emoji = 'NEGATIVO', '🔴'
    else:
        label, emoji = 'NEUTRAL', '⚪'
    
    return {
        'sentiment_score': sentiment,
        'sentiment_label': label,
        'emoji': emoji,
        'news_count': 0,
        'recent_news': [],
        'recommendation': get_sentiment_recommendation(sentiment),
        'note': 'Sentiment simulado - Configura API key para datos reales'
    }


def get_sentiment_recommendation(sentiment_score):
    """
    Genera recomendación basada en sentiment.
    
    Args:
        sentiment_score: Score de sentiment (-1 a 1)
        
    Returns:
        str: Recomendación
    """
    if sentiment_score > 0.15:
        return "Sentiment muy positivo - Apoya señales de compra"
    elif sentiment_score > 0.05:
        return "Sentiment positivo - Favorable para longs"
    elif sentiment_score > -0.05:
        return "Sentiment neutral - Seguir análisis técnico"
    elif sentiment_score > -0.15:
        return "Sentiment negativo - Precaución con longs"
    else:
        return "Sentiment muy negativo - Evitar compras, considerar shorts"


def get_fear_greed_index():
    """
    Obtiene el Fear & Greed Index.
    
    Returns:
        dict: Índice de miedo/codicia
    """
    try:
        # API pública del Fear & Greed Index
        url = "https://api.alternative.me/fng/"
        response = requests.get(url, timeout=10)
        data = response.json()
        
        if 'data' in data and len(data['data']) > 0:
            current = data['data'][0]
            value = int(current['value'])
            classification = current['value_classification'].upper()
            
            return {
                'value': value,
                'classification': classification,
                'emoji': get_fng_emoji(classification),
                'recommendation': get_fng_recommendation(value),
                'timestamp': current['timestamp']
            }
    except Exception as e:
        print(f"Error obteniendo F&G Index: {e}")
    
    return {
        'value': 50,
        'classification': 'NEUTRAL',
        'emoji': '⚪',
        'recommendation': 'Datos no disponibles',
        'timestamp': datetime.now().isoformat()
    }


def get_fng_emoji(classification):
    """Obtiene emoji para F&G classification."""
    emoji_map = {
        'EXTREME FEAR': '😨',
        'FEAR': '😰',
        'NEUTRAL': '😐',
        'GREED': '😃',
        'EXTREME GREED': '🤑'
    }
    return emoji_map.get(classification, '😐')


def get_fng_recommendation(value):
    """
    Genera recomendación basada en F&G Index.
    
    Args:
        value: Valor del índice (0-100)
        
    Returns:
        str: Recomendación
    """
    if value < 25:
        return "Miedo Extremo - Oportunidad de compra contrarian"
    elif value < 45:
        return "Miedo - Posible oportunidad de compra"
    elif value < 55:
        return "Neutral - Seguir análisis técnico"
    elif value < 75:
        return "Codicia - Precaución, posibles tops"
    else:
        return "Codicia Extrema - Alto riesgo de corrección"

