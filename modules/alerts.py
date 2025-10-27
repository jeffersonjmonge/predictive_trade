"""Alert system for notifications"""

import requests
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime


class AlertSystem:
    """Sistema de alertas multi-canal."""
    
    def __init__(self, telegram_token=None, telegram_chat_id=None, email_config=None):
        """
        Inicializa el sistema de alertas.
        
        Args:
            telegram_token: Token del bot de Telegram
            telegram_chat_id: ID del chat de Telegram
            email_config: Dict con configuración de email
        """
        self.telegram_token = telegram_token
        self.telegram_chat_id = telegram_chat_id
        self.email_config = email_config or {}
    
    def send_telegram(self, message):
        """
        Envía alerta por Telegram.
        
        Args:
            message: Mensaje a enviar
            
        Returns:
            bool: True si se envió exitosamente
        """
        if not self.telegram_token or not self.telegram_chat_id:
            return False
        
        try:
            url = f"https://api.telegram.org/bot{self.telegram_token}/sendMessage"
            payload = {
                'chat_id': self.telegram_chat_id,
                'text': message,
                'parse_mode': 'Markdown'
            }
            response = requests.post(url, json=payload, timeout=10)
            return response.status_code == 200
        except Exception as e:
            print(f"Error enviando Telegram: {e}")
            return False
    
    def send_email(self, subject, message):
        """
        Envía alerta por email.
        
        Args:
            subject: Asunto del email
            message: Cuerpo del mensaje
            
        Returns:
            bool: True si se envió exitosamente
        """
        if not self.email_config:
            return False
        
        try:
            msg = MIMEMultipart()
            msg['From'] = self.email_config.get('from')
            msg['To'] = self.email_config.get('to')
            msg['Subject'] = subject
            
            msg.attach(MIMEText(message, 'plain'))
            
            server = smtplib.SMTP(
                self.email_config.get('smtp_server', 'smtp.gmail.com'),
                self.email_config.get('smtp_port', 587)
            )
            server.starttls()
            server.login(
                self.email_config.get('from'),
                self.email_config.get('password')
            )
            
            server.send_message(msg)
            server.quit()
            return True
        
        except Exception as e:
            print(f"Error enviando email: {e}")
            return False
    
    def alert_signal(self, ticker, signal, price, confidence):
        """
        Envía alerta de nueva señal.
        
        Args:
            ticker: Símbolo del activo
            signal: Señal generada
            price: Precio actual
            confidence: Nivel de confianza
        """
        emoji = {
            'STRONG_BUY': '🟢🟢',
            'BUY': '🟢',
            'HOLD': '⚪',
            'SELL': '🔴',
            'STRONG_SELL': '🔴🔴'
        }.get(signal, '⚪')
        
        message = f"""
🚨 NUEVA SEÑAL - {ticker}

{emoji} **{signal}**
💰 Precio: ${price:.2f}
🎯 Confianza: {confidence}
⏰ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Revisa el dashboard para detalles completos.
"""
        
        self.send_telegram(message)
        self.send_email(f"🚨 Señal {signal} - {ticker}", message)
    
    def alert_price(self, ticker, price, target_price, alert_type='TARGET'):
        """
        Envía alerta de precio alcanzado.
        
        Args:
            ticker: Símbolo del activo
            price: Precio actual
            target_price: Precio objetivo
            alert_type: Tipo de alerta (TARGET, STOP_LOSS, TAKE_PROFIT)
        """
        emoji_map = {
            'TARGET': '🎯',
            'STOP_LOSS': '🛑',
            'TAKE_PROFIT': '✅'
        }
        
        message = f"""
{emoji_map.get(alert_type, '🔔')} ALERTA DE PRECIO - {ticker}

Precio actual: ${price:.2f}
Precio objetivo: ${target_price:.2f}
Tipo: {alert_type}
⏰ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
        
        self.send_telegram(message)
        self.send_email(f"🔔 Alerta {alert_type} - {ticker}", message)


def create_alert_config_template():
    """
    Crea template de configuración para alertas.
    
    Returns:
        dict: Template de configuración
    """
    return {
        'telegram': {
            'enabled': False,
            'token': 'YOUR_BOT_TOKEN_HERE',
            'chat_id': 'YOUR_CHAT_ID_HERE',
            'instructions': """
            Para configurar Telegram:
            1. Habla con @BotFather en Telegram
            2. Crea un nuevo bot con /newbot
            3. Copia el token que te da
            4. Inicia chat con tu bot
            5. Obtén tu chat_id visitando:
               https://api.telegram.org/bot<TOKEN>/getUpdates
            """
        },
        'email': {
            'enabled': False,
            'from': 'tu_email@gmail.com',
            'to': 'destino@gmail.com',
            'password': 'tu_app_password',
            'smtp_server': 'smtp.gmail.com',
            'smtp_port': 587,
            'instructions': """
            Para configurar Gmail:
            1. Habilita 2FA en tu cuenta Google
            2. Ve a: Gestionar tu cuenta Google > Seguridad
            3. Busca "Contraseñas de aplicaciones"
            4. Genera una contraseña para "Mail"
            5. Usa esa contraseña aquí (no tu contraseña normal)
            """
        }
    }

