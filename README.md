# QuantumLeap Trader

Trading dashboard with technical analysis and machine learning.

## Features

- Technical analysis with 30+ indicators
- Machine learning price predictions (LSTM, GRU, Random Forest, Gradient Boosting)
- Multi-timeframe analysis (1h, 4h, 1d, 1w)
- Automated risk management (stop-loss, take-profit, position sizing)
- Strategy backtesting
- Trade journal
- Real-time alerts

## Quick Start

```bash
# Run the application
EJECUTAR.bat
```

Open browser at: `http://localhost:8501`

## Usage

1. **Backtesting** (recommended first)
   - Select Backtesting mode
   - Choose asset (e.g., AAPL)
   - Run backtest
   - Verify Win Rate > 60%

2. **Analysis**
   - Select Complete Analysis mode
   - Enable PRO features
   - Set your capital
   - Analyze asset
   - Follow the trading plan

3. **Trading Plan**
   - System calculates entry, stop-loss, and take-profit levels
   - Position size based on risk management
   - Step-by-step execution plan

## Requirements

- Python 3.9+
- See `requirements.txt` for dependencies

## Installation

Dependencies are automatically installed when running `EJECUTAR.bat`

## Technical Stack

- Streamlit (UI)
- TensorFlow/Keras (LSTM, GRU)
- scikit-learn (RF, GB)
- pandas, NumPy (data processing)
- yfinance, ccxt (market data)
- ta, pandas-ta (technical indicators)
- Plotly (visualizations)

## Risk Warning

Trading involves substantial risk of loss. This tool is for educational purposes only and does not constitute financial advice. Only trade with money you can afford to lose. Consult a licensed financial advisor before making investment decisions.

## License

MIT License - See LICENSE file for details

---

QuantumLeap Trader © 2025
