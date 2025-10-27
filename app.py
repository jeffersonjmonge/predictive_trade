"""
QuantumLeap Trader - Dashboard de Trading con Análisis Técnico y ML
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import numpy as np

# Importar módulos personalizados
from modules.data_loader import load_data, get_latest_price
from modules.technical_analysis import (
    calculate_indicators, 
    get_indicator_summary,
    interpret_rsi,
    interpret_macd
)
from modules.model_builder import (
    create_lstm_model,
    prepare_data_for_lstm,
    train_model,
    predict_future_price
)
from modules.trading_logic import (
    generate_signals,
    get_current_signal,
    get_signal_emoji,
    get_signal_color,
    generate_recommendation
)

# Configuración de la página
st.set_page_config(
    page_title="QuantumLeap Trader",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilos CSS personalizados
st.markdown("""
    <style>
    .big-font {
        font-size: 30px !important;
        font-weight: bold;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    </style>
    """, unsafe_allow_html=True)


def main():
    """Función principal de la aplicación."""
    
    # Título principal
    st.title("📈 QuantumLeap Trader")
    st.markdown("**Trading Dashboard con Análisis Técnico Avanzado**")
    st.markdown("---")
    
    # ========== SIDEBAR: CONFIGURACIÓN ==========
    with st.sidebar:
        st.header("⚙️ Configuración")
        
        # Selector de tipo de activo
        asset_type = st.radio(
            "Tipo de Activo",
            ["Acciones", "Criptomonedas"],
            help="Seleccione el tipo de activo a analizar"
        )
        
        # Campo de ticker
        if asset_type == "Acciones":
            ticker = st.text_input(
                "Ticker del Activo",
                value="AAPL",
                help="Ejemplo: AAPL, MSFT, TSLA, GOOGL"
            ).upper()
        else:
            ticker = st.text_input(
                "Par de Trading",
                value="BTC/USDT",
                help="Ejemplo: BTC/USDT, ETH/USDT, BNB/USDT"
            ).upper()
        
        # Selector de rango de fechas
        st.subheader("📅 Rango de Datos")
        
        # Fecha de fin (hoy)
        end_date = datetime.now()
        
        # Selector de período
        period = st.selectbox(
            "Período Histórico",
            ["1 Mes", "3 Meses", "6 Meses", "1 Año", "2 Años", "Personalizado"],
            index=3
        )
        
        if period == "Personalizado":
            col1, col2 = st.columns(2)
            with col1:
                start_date = st.date_input(
                    "Fecha Inicio",
                    value=end_date - timedelta(days=365)
                )
            with col2:
                end_date_input = st.date_input(
                    "Fecha Fin",
                    value=end_date
                )
                end_date = datetime.combine(end_date_input, datetime.min.time())
            start_date = datetime.combine(start_date, datetime.min.time())
        else:
            period_days = {
                "1 Mes": 30,
                "3 Meses": 90,
                "6 Meses": 180,
                "1 Año": 365,
                "2 Años": 730
            }
            start_date = end_date - timedelta(days=period_days[period])
        
        st.markdown("---")
        
        # Opciones avanzadas
        st.subheader("🤖 Opciones de IA")
        enable_prediction = st.checkbox(
            "Activar Predicción de Precios con IA",
            value=True,
            help="Usa un modelo LSTM para predecir el precio futuro"
        )
        
        if enable_prediction:
            epochs = st.slider(
                "Épocas de Entrenamiento",
                min_value=10,
                max_value=100,
                value=50,
                step=10,
                help="Más épocas = mejor precisión pero más tiempo de entrenamiento"
            )
        
        st.markdown("---")
        
        # Botón de análisis
        analyze_button = st.button("🚀 Analizar Activo", type="primary", use_container_width=True)
    
    # ========== ÁREA PRINCIPAL ==========
    if analyze_button:
        if not ticker:
            st.error("❌ Por favor, ingrese un ticker válido")
            return
        
        try:
            # Mostrar spinner de carga
            with st.spinner(f"📊 Cargando datos de {ticker}..."):
                df = load_data(ticker, start_date, end_date)
            
            if df.empty:
                st.error(f"❌ No se pudieron cargar datos para {ticker}")
                return
            
            st.success(f"✅ Datos cargados exitosamente: {len(df)} días de historia")
            
            # Calcular indicadores técnicos
            with st.spinner("🔍 Calculando indicadores técnicos..."):
                df = calculate_indicators(df)
            
            # Generar señales de trading
            with st.spinner("📡 Generando señales de trading..."):
                df = generate_signals(df)
            
            # Obtener señal actual
            current_signal, signal_strength = get_current_signal(df)
            current_price = df['close'].iloc[-1]
            indicator_summary = get_indicator_summary(df)
            
            # ========== SECCIÓN 1: MÉTRICAS PRINCIPALES ==========
            st.header("📊 Estado Actual del Mercado")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                price_change = df['close'].iloc[-1] - df['close'].iloc[-2] if len(df) > 1 else 0
                price_change_pct = (price_change / df['close'].iloc[-2] * 100) if len(df) > 1 else 0
                st.metric(
                    "Precio Actual",
                    f"${current_price:.2f}",
                    f"{price_change_pct:+.2f}%"
                )
            
            with col2:
                st.metric(
                    "Volumen (24h)",
                    f"{df['volume'].iloc[-1]:,.0f}",
                    None
                )
            
            with col3:
                rsi_value = indicator_summary.get('RSI', 0)
                rsi_interpretation = interpret_rsi(rsi_value)
                st.metric(
                    "RSI (14)",
                    f"{rsi_value:.1f}",
                    rsi_interpretation
                )
            
            with col4:
                macd_value = indicator_summary.get('MACD', 0)
                macd_signal_value = indicator_summary.get('MACD Signal', 0)
                macd_interpretation = interpret_macd(macd_value, macd_signal_value)
                st.metric(
                    "MACD",
                    f"{macd_value:.4f}",
                    macd_interpretation
                )
            
            st.markdown("---")
            
            # ========== SECCIÓN 2: SEÑAL ACTUAL Y PREDICCIÓN ==========
            col_left, col_right = st.columns([1, 1])
            
            with col_left:
                st.header("🎯 Señal Actual")
                signal_color = get_signal_color(current_signal)
                st.markdown(
                    f"<h1 style='text-align: center; color: {signal_color};'>"
                    f"{current_signal.replace('_', ' ')} {get_signal_emoji(current_signal)}"
                    f"</h1>",
                    unsafe_allow_html=True
                )
            
            predicted_price = None
            if enable_prediction:
                with col_right:
                    st.header("🤖 Predicción IA")
                    
                    with st.spinner("🧠 Entrenando modelo LSTM..."):
                        try:
                            # Preparar datos para LSTM
                            X_train, y_train, scaler, last_sequence = prepare_data_for_lstm(df)
                            
                            if len(X_train) < 10:
                                st.warning("⚠️ Datos insuficientes para entrenar el modelo (mínimo 70 días)")
                            else:
                                # Crear y entrenar modelo
                                model = create_lstm_model((X_train.shape[1], 1))
                                
                                # Entrenar con manejo de errores
                                try:
                                    history = train_model(model, X_train, y_train, epochs=epochs)
                                except Exception as train_error:
                                    st.error(f"❌ Error al entrenar: {str(train_error)}")
                                    st.info("💡 Sugerencia: Prueba con un período más largo (1 año) o reduce las épocas a 20")
                                    raise
                                
                                # Predecir precio futuro
                                predicted_price = predict_future_price(model, scaler, last_sequence)
                                
                                # Mostrar predicción
                                price_diff = predicted_price - current_price
                                price_diff_pct = (price_diff / current_price) * 100
                                
                                st.metric(
                                    "Precio Predicho (Mañana)",
                                    f"${predicted_price:.2f}",
                                    f"{price_diff_pct:+.2f}%"
                                )
                                
                                # Mostrar confianza del modelo
                                if history and hasattr(history, 'history') and 'loss' in history.history:
                                    final_loss = history.history['loss'][-1]
                                    confidence = max(0, min(100, (1 - final_loss) * 100))
                                    st.progress(confidence / 100)
                                    st.caption(f"Confianza del modelo: {confidence:.1f}%")
                        
                        except ValueError as ve:
                            st.error(f"❌ Error en datos: {str(ve)}")
                            st.info("💡 Sugerencia: Selecciona un período más largo (1 año mínimo)")
                        except Exception as e:
                            st.error(f"❌ Error en predicción: {str(e)}")
                            st.info("💡 Puedes continuar usando el análisis técnico sin la predicción de IA")
            
            st.markdown("---")
            
            # ========== SECCIÓN 3: RECOMENDACIÓN ==========
            if predicted_price:
                st.header("💡 Recomendación del Sistema")
                recommendation = generate_recommendation(
                    current_signal,
                    predicted_price,
                    current_price,
                    indicator_summary
                )
                st.markdown(recommendation)
                st.markdown("---")
            
            # ========== SECCIÓN 4: GRÁFICOS INTERACTIVOS ==========
            st.header("📈 Análisis Técnico Visual")
            
            # Crear figura con subplots
            fig = make_subplots(
                rows=4, cols=1,
                shared_xaxes=True,
                vertical_spacing=0.05,
                row_heights=[0.5, 0.15, 0.15, 0.2],
                subplot_titles=(
                    f'{ticker} - Precio y Medias Móviles',
                    'RSI (14)',
                    'Estocástico',
                    'MACD'
                )
            )
            
            # ========== GRÁFICO 1: CANDLESTICK CON MEDIAS MÓVILES Y BANDAS DE BOLLINGER ==========
            # Candlestick
            fig.add_trace(
                go.Candlestick(
                    x=df['date'],
                    open=df['open'],
                    high=df['high'],
                    low=df['low'],
                    close=df['close'],
                    name='Precio',
                    increasing_line_color='#00CC00',
                    decreasing_line_color='#CC0000'
                ),
                row=1, col=1
            )
            
            # Medias Móviles
            fig.add_trace(
                go.Scatter(
                    x=df['date'],
                    y=df['sma_50'],
                    name='SMA 50',
                    line=dict(color='blue', width=1.5)
                ),
                row=1, col=1
            )
            
            fig.add_trace(
                go.Scatter(
                    x=df['date'],
                    y=df['ema_21'],
                    name='EMA 21',
                    line=dict(color='orange', width=1.5)
                ),
                row=1, col=1
            )
            
            # Bandas de Bollinger
            fig.add_trace(
                go.Scatter(
                    x=df['date'],
                    y=df['bb_high'],
                    name='BB Superior',
                    line=dict(color='gray', width=1, dash='dash'),
                    opacity=0.5
                ),
                row=1, col=1
            )
            
            fig.add_trace(
                go.Scatter(
                    x=df['date'],
                    y=df['bb_low'],
                    name='BB Inferior',
                    line=dict(color='gray', width=1, dash='dash'),
                    fill='tonexty',
                    opacity=0.2
                ),
                row=1, col=1
            )
            
            # Señales de compra/venta
            buy_signals = df[df['signal'].isin(['BUY', 'STRONG_BUY'])]
            sell_signals = df[df['signal'].isin(['SELL', 'STRONG_SELL'])]
            
            if not buy_signals.empty:
                fig.add_trace(
                    go.Scatter(
                        x=buy_signals['date'],
                        y=buy_signals['low'] * 0.99,
                        mode='markers',
                        name='Señal Compra',
                        marker=dict(
                            symbol='triangle-up',
                            size=15,
                            color='#00CC00',
                            line=dict(width=1, color='white')
                        )
                    ),
                    row=1, col=1
                )
            
            if not sell_signals.empty:
                fig.add_trace(
                    go.Scatter(
                        x=sell_signals['date'],
                        y=sell_signals['high'] * 1.01,
                        mode='markers',
                        name='Señal Venta',
                        marker=dict(
                            symbol='triangle-down',
                            size=15,
                            color='#CC0000',
                            line=dict(width=1, color='white')
                        )
                    ),
                    row=1, col=1
                )
            
            # ========== GRÁFICO 2: RSI ==========
            fig.add_trace(
                go.Scatter(
                    x=df['date'],
                    y=df['rsi'],
                    name='RSI',
                    line=dict(color='purple', width=2)
                ),
                row=2, col=1
            )
            
            # Líneas de referencia RSI
            fig.add_hline(y=70, line_dash="dash", line_color="red", opacity=0.5, row=2, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="green", opacity=0.5, row=2, col=1)
            fig.add_hline(y=50, line_dash="dot", line_color="gray", opacity=0.3, row=2, col=1)
            
            # ========== GRÁFICO 3: ESTOCÁSTICO ==========
            fig.add_trace(
                go.Scatter(
                    x=df['date'],
                    y=df['stoch_k'],
                    name='%K',
                    line=dict(color='blue', width=1.5)
                ),
                row=3, col=1
            )
            
            fig.add_trace(
                go.Scatter(
                    x=df['date'],
                    y=df['stoch_d'],
                    name='%D',
                    line=dict(color='red', width=1.5)
                ),
                row=3, col=1
            )
            
            # Líneas de referencia Estocástico
            fig.add_hline(y=80, line_dash="dash", line_color="red", opacity=0.5, row=3, col=1)
            fig.add_hline(y=20, line_dash="dash", line_color="green", opacity=0.5, row=3, col=1)
            
            # ========== GRÁFICO 4: MACD ==========
            fig.add_trace(
                go.Scatter(
                    x=df['date'],
                    y=df['macd'],
                    name='MACD',
                    line=dict(color='blue', width=2)
                ),
                row=4, col=1
            )
            
            fig.add_trace(
                go.Scatter(
                    x=df['date'],
                    y=df['macd_signal'],
                    name='Signal',
                    line=dict(color='red', width=1.5)
                ),
                row=4, col=1
            )
            
            # Histograma MACD
            colors = ['green' if val >= 0 else 'red' for val in df['macd_diff']]
            fig.add_trace(
                go.Bar(
                    x=df['date'],
                    y=df['macd_diff'],
                    name='Histograma',
                    marker_color=colors,
                    opacity=0.5
                ),
                row=4, col=1
            )
            
            # Configuración del layout
            fig.update_layout(
                height=1200,
                showlegend=True,
                xaxis_rangeslider_visible=False,
                hovermode='x unified',
                template='plotly_white'
            )
            
            # Actualizar ejes Y
            fig.update_yaxes(title_text="Precio ($)", row=1, col=1)
            fig.update_yaxes(title_text="RSI", row=2, col=1, range=[0, 100])
            fig.update_yaxes(title_text="Estocástico", row=3, col=1, range=[0, 100])
            fig.update_yaxes(title_text="MACD", row=4, col=1)
            
            # Mostrar gráfico
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("---")
            
            # ========== SECCIÓN 5: RESUMEN DE INDICADORES ==========
            st.header("📋 Resumen de Indicadores Técnicos")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.subheader("Medias Móviles")
                st.metric("SMA 50", f"${indicator_summary.get('SMA 50', 0):.2f}")
                st.metric("EMA 21", f"${indicator_summary.get('EMA 21', 0):.2f}")
            
            with col2:
                st.subheader("Indicadores de Momento")
                st.metric("RSI", f"{indicator_summary.get('RSI', 0):.1f}", interpret_rsi(indicator_summary.get('RSI')))
                st.metric("Estocástico %K", f"{indicator_summary.get('Estocástico %K', 0):.1f}")
                st.metric("Estocástico %D", f"{indicator_summary.get('Estocástico %D', 0):.1f}")
            
            with col3:
                st.subheader("MACD")
                st.metric("MACD", f"{indicator_summary.get('MACD', 0):.4f}")
                st.metric("Señal MACD", f"{indicator_summary.get('MACD Signal', 0):.4f}")
                st.metric("ATR", f"{indicator_summary.get('ATR', 0):.2f}")
            
            st.markdown("---")
            
            # ========== SECCIÓN 6: TABLA DE DATOS ==========
            with st.expander("📊 Ver Datos Históricos"):
                display_df = df[['date', 'open', 'high', 'low', 'close', 'volume', 'signal']].tail(50)
                
                # Intentar usar background_gradient, si falla usar formato simple
                try:
                    st.dataframe(
                        display_df.style.background_gradient(subset=['close'], cmap='RdYlGn'),
                        use_container_width=True
                    )
                except ImportError:
                    # Si matplotlib no está disponible, mostrar tabla simple
                    st.dataframe(display_df, use_container_width=True)
                except Exception:
                    # Cualquier otro error, mostrar tabla simple
                    st.dataframe(display_df, use_container_width=True)
        
        except Exception as e:
            st.error(f"❌ Error al procesar el análisis: {str(e)}")
            st.exception(e)
    
    else:
        # Pantalla de bienvenida
        st.info("👈 Configura los parámetros en la barra lateral y presiona '🚀 Analizar Activo' para comenzar")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("📊 Análisis Técnico")
            st.write("""
            - Medias Móviles (SMA, EMA)
            - RSI y Estocástico
            - MACD
            - Bandas de Bollinger
            """)
        
        with col2:
            st.subheader("🤖 Inteligencia Artificial")
            st.write("""
            - Modelo LSTM
            - Predicción de precios
            - Análisis de tendencias
            - Confianza del modelo
            """)
        
        with col3:
            st.subheader("📡 Señales de Trading")
            st.write("""
            - Confluencia de indicadores
            - Señales de compra/venta
            - Recomendaciones
            - Niveles de fuerza
            """)
    
    # ========== FOOTER: ADVERTENCIA DE RIESGO ==========
    st.markdown("---")
    st.warning("""
    ⚠️ **Advertencia de Riesgo:** El trading de activos financieros implica un alto riesgo de pérdida. 
    Esta herramienta es solo para fines informativos y educativos. NO constituye asesoramiento financiero. 
    Realice su propia investigación y consulte con un asesor financiero profesional antes de tomar decisiones de inversión. 
    No invierta dinero que no pueda permitirse perder.
    """)
    
    st.markdown("---")
    st.caption("QuantumLeap Trader © 2025")


if __name__ == "__main__":
    main()

