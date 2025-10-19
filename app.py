import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import os

# ============= PAGE CONFIGURATION =============
st.set_page_config(
    page_title="Support Bot",
    layout="wide",
    initial_sidebar_state="collapsed",
    menu_items=None
)

# ============= CUSTOM CSS STYLING =============
st.markdown("""
    <style>
        * {
            margin: 0;
            padding: 0;
        }
        
        body {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        
        .main {
            background: #f8f9fa;
        }
        
        .header-container {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 30px 20px;
            border-radius: 15px;
            margin-bottom: 20px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
            color: white;
            text-align: center;
        }
        
        .logo-container {
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 15px;
            margin-bottom: 10px;
        }
        
        .logo {
            width: 60px;
            height: 60px;
            background: white;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 35px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        }
        
        .header-title {
            font-size: 28px;
            font-weight: 700;
            margin: 0;
        }
        
        .header-subtitle {
            font-size: 14px;
            opacity: 0.9;
            margin-top: 5px;
        }
        
        .chat-container {
            max-width: 900px;
            margin: 0 auto;
        }
        
        .chat-message {
            padding: 12px 16px;
            border-radius: 12px;
            margin: 8px 0;
            max-width: 85%;
            word-wrap: break-word;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }
        
        .user-message {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            margin-left: auto;
            border-bottom-right-radius: 4px;
        }
        
        .bot-message {
            background: white;
            color: #333;
            margin-right: auto;
            border: 1px solid #e0e0e0;
            border-bottom-left-radius: 4px;
        }
        
        .input-container {
            background: white;
            padding: 15px;
            border-radius: 12px;
            margin-top: 20px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        }
        
        .faq-item {
            background: white;
            padding: 15px;
            margin: 10px 0;
            border-radius: 10px;
            border-left: 4px solid #667eea;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            transition: all 0.3s ease;
        }
        
        .faq-item:hover {
            box-shadow: 0 5px 15px rgba(0,0,0,0.15);
            transform: translateY(-2px);
        }
        
        .faq-question {
            font-weight: 600;
            color: #667eea;
            margin-bottom: 8px;
            cursor: pointer;
        }
        
        .faq-answer {
            color: #555;
            line-height: 1.6;
        }
        
        .badge {
            display: inline-block;
            background: #667eea;
            color: white;
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 12px;
            margin-top: 8px;
        }
        
        .tabs-container {
            display: flex;
            gap: 10px;
            margin-bottom: 20px;
            justify-content: center;
        }
        
        .tab-btn {
            background: white;
            border: 2px solid #667eea;
            color: #667eea;
            padding: 10px 20px;
            border-radius: 25px;
            cursor: pointer;
            font-weight: 600;
            transition: all 0.3s ease;
        }
        
        .tab-btn.active {
            background: #667eea;
            color: white;
        }
        
        .tab-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
        }
    </style>
""", unsafe_allow_html=True)

# ============= CONFIGURATION =============
class Config:
    CSV_FILE_PATH = "customer_support_dataset.csv"

# ============= CHATBOT CLASS =============
class SupportBot:
    def __init__(self):
        self.dataset = self.load_dataset()
        self.model = None
        if self.dataset is not None and len(self.dataset) > 0:
            self.train_ml_model()
    
    def load_dataset(self):
        try:
            if os.path.exists(Config.CSV_FILE_PATH):
                df = pd.read_csv(Config.CSV_FILE_PATH)
                return df
            else:
                return None
        except:
            return None
    
    def train_ml_model(self):
        try:
            if self.dataset is None or len(self.dataset) == 0:
                return
            
            msg_col = None
            for col in self.dataset.columns:
                if 'customer' in col.lower() or 'message' in col.lower() or 'question' in col.lower():
                    msg_col = col
                    break
            
            if msg_col is None:
                return
            
            X = self.dataset[msg_col].values
            
            intent_col = None
            for col in self.dataset.columns:
                if 'intent' in col.lower() or 'category' in col.lower():
                    intent_col = col
                    break
            
            if intent_col is None:
                return
            
            y = self.dataset[intent_col].values
            
            self.model = Pipeline([
                ('tfidf', TfidfVectorizer(max_features=500, stop_words='english')),
                ('classifier', MultinomialNB())
            ])
            self.model.fit(X, y)
        except:
            pass
    
    def predict_intent(self, user_input):
        if self.model is None:
            return None, 0.0
        try:
            intent = self.model.predict([user_input])[0]
            confidence = np.max(self.model.predict_proba([user_input]))
            return intent, round(confidence, 3)
        except:
            return None, 0.0
    
    def find_dataset_response(self, intent):
        if self.dataset is None or intent is None:
            return None
        try:
            intent_col = None
            for col in self.dataset.columns:
                if 'intent' in col.lower() or 'category' in col.lower():
                    intent_col = col
                    break
            
            if intent_col is None:
                return None
            
            matches = self.dataset[self.dataset[intent_col] == intent]
            
            if not matches.empty:
                response_col = None
                for col in self.dataset.columns:
                    if 'agent' in col.lower() or 'response' in col.lower():
                        response_col = col
                        break
                
                if response_col:
                    return matches.iloc[0][response_col]
        except:
            pass
        
        return None
    
    def get_response(self, user_input):
        intent, confidence = self.predict_intent(user_input)
        
        if confidence > 0.5:
            dataset_response = self.find_dataset_response(intent)
            if dataset_response:
                return dataset_response, intent, confidence, "dataset"
        
        creative_response = self.generate_creative_response(user_input, intent)
        return creative_response, intent, confidence, "creative"
    
    def generate_creative_response(self, user_input, intent):
        lower_input = user_input.lower()
        
        if any(word in lower_input for word in ['order', 'purchase', 'buy', 'where', 'status']):
            return "I'd be happy to help you with your order! To track your package or get specific details, could you share your order number? Once I have that, I can provide you with the most up-to-date information about your delivery status."
        
        elif any(word in lower_input for word in ['return', 'refund', 'send back', 'exchange', 'wrong size']):
            return "No problem at all! We make returns easy. Our standard policy allows returns within 30 days of purchase. What exactly would you like to do - return, exchange, or get a refund?"
        
        elif any(word in lower_input for word in ['shipping', 'delivery', 'track', 'package', 'arrived']):
            return "I can definitely help with shipping questions! We offer multiple shipping options depending on your needs. If you're tracking a specific package, just provide your order number and I'll give you the latest updates."
        
        elif any(word in lower_input for word in ['price', 'cost', 'charge', 'pay', 'billing', 'invoice']):
            return "I understand billing questions can be concerning. Whether it's about pricing, payment methods, or invoice information, I'm here to assist. Could you tell me more specifically what's going on?"
        
        elif any(word in lower_input for word in ['account', 'password', 'login', 'email', 'sign up']):
            return "Technical account issues can be frustrating! I can help you with account access, password resets, and email verification. What's the issue you're experiencing?"
        
        elif any(word in lower_input for word in ['discount', 'coupon', 'code', 'promo', 'sale', 'offer']):
            return "Great question about discounts! We have various promotions and offers available. If you have a coupon code or want to know about current deals, I can help you apply them."
        
        elif any(word in lower_input for word in ['product', 'item', 'damaged', 'defective', 'broken']):
            return "I'm sorry to hear you're having an issue with your product. We take quality seriously and want to make things right. Could you describe what's happening?"
        
        else:
            return "That's a great question! I'm here to help with customer support inquiries. Can you tell me a bit more about what you're looking for? That way I can better assist you."
    
    def get_faq(self):
        if self.dataset is None or len(self.dataset) == 0:
            return {}
        
        faqs = {}
        try:
            msg_col = None
            for col in self.dataset.columns:
                if 'customer' in col.lower() or 'message' in col.lower():
                    msg_col = col
                    break
            
            response_col = None
            for col in self.dataset.columns:
                if 'agent' in col.lower() or 'response' in col.lower():
                    response_col = col
                    break
            
            if msg_col and response_col:
                for idx, row in self.dataset.head(10).iterrows():
                    faqs[f"Q{idx+1}"] = {
                        'question': row[msg_col],
                        'answer': row[response_col]
                    }
        except:
            pass
        
        return faqs

# ============= STREAMLIT UI =============
def main():
    if 'bot' not in st.session_state:
        st.session_state.bot = SupportBot()
    
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    
    if 'page' not in st.session_state:
        st.session_state.page = 'chat'
    
    # Header with Logo
    st.markdown("""
        <div class="header-container">
            <div class="logo-container">
                <div class="logo">💬</div>
                <div>
                    <h1 class="header-title">Support Assistant</h1>
                </div>
            </div>
            <p class="header-subtitle">Get instant help with your questions</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Navigation Tabs
    col1, col2 = st.columns(2)
    with col1:
        if st.button("💬 Chat", use_container_width=True, key="chat_btn"):
            st.session_state.page = 'chat'
    with col2:
        if st.button("❓ FAQ", use_container_width=True, key="faq_btn"):
            st.session_state.page = 'faq'
    
    st.divider()
    
    # ============= CHAT PAGE =============
    if st.session_state.page == 'chat':
        st.subheader("How can we help you today?")
        
        # Chat display container
        chat_placeholder = st.container()
        
        with chat_placeholder:
            if len(st.session_state.messages) == 0:
                st.info("Start a conversation by typing your question below!")
            
            for message in st.session_state.messages:
                if message["role"] == "user":
                    st.markdown(f"""
                        <div style="display: flex; justify-content: flex-end; margin: 10px 0;">
                            <div class="chat-message user-message">
                                <strong>You:</strong> {message["content"]}
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                        <div style="display: flex; justify-content: flex-start; margin: 10px 0;">
                            <div class="chat-message bot-message">
                                <strong>Support Bot:</strong> {message["content"]}
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
        
        # Input section
        st.markdown("<br>", unsafe_allow_html=True)
        
        col1, col2 = st.columns([0.85, 0.15])
        
        with col1:
            user_input = st.text_input(
                "Type your message...",
                placeholder="Ask me anything!",
                label_visibility="collapsed",
                key="user_input"
            )
        
        with col2:
            send_btn = st.button("Send", use_container_width=True, key="send_btn")
        
        if send_btn and user_input:
            st.session_state.messages.append({"role": "user", "content": user_input})
            
            response, intent, confidence, source = st.session_state.bot.get_response(user_input)
            st.session_state.messages.append({"role": "assistant", "content": response})
            
            st.rerun()
    
    # ============= FAQ PAGE =============
    elif st.session_state.page == 'faq':
        st.subheader("Frequently Asked Questions")
        
        faq = st.session_state.bot.get_faq()
        
        if faq:
            for key, content in faq.items():
                st.markdown(f"""
                    <div class="faq-item">
                        <div class="faq-question">❓ {content['question']}</div>
                        <div class="faq-answer">{content['answer']}</div>
                    </div>
                """, unsafe_allow_html=True)
        else:
            st.warning("No FAQ data available. Please make sure your CSV file is in the correct location.")

if __name__ == "__main__":
    main()