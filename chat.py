import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import os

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
        """Load CSV dataset"""
        try:
            if os.path.exists(Config.CSV_FILE_PATH):
                df = pd.read_csv(Config.CSV_FILE_PATH)
                return df
            else:
                return None
        except Exception as e:
            return None
    
    def train_ml_model(self):
        """Train ML model"""
        try:
            if self.dataset is None or len(self.dataset) == 0:
                return
            
            # Check for customer_message column (flexible naming)
            msg_col = None
            for col in self.dataset.columns:
                if 'customer' in col.lower() or 'message' in col.lower() or 'question' in col.lower():
                    msg_col = col
                    break
            
            if msg_col is None:
                return
            
            X = self.dataset[msg_col].values
            
            # Check for intent column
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
            
        except Exception as e:
            pass
    
    def predict_intent(self, user_input):
        """Predict intent with confidence"""
        if self.model is None:
            return None, 0.0
        
        try:
            intent = self.model.predict([user_input])[0]
            confidence = np.max(self.model.predict_proba([user_input]))
            return intent, round(confidence, 3)
        except:
            return None, 0.0
    
    def find_dataset_response(self, intent):
        """Find response from dataset based on intent"""
        if self.dataset is None or intent is None:
            return None
        
        try:
            # Find intent column
            intent_col = None
            for col in self.dataset.columns:
                if 'intent' in col.lower() or 'category' in col.lower():
                    intent_col = col
                    break
            
            if intent_col is None:
                return None
            
            matches = self.dataset[self.dataset[intent_col] == intent]
            
            if not matches.empty:
                # Find agent_response column
                response_col = None
                for col in self.dataset.columns:
                    if 'agent' in col.lower() or 'response' in col.lower():
                        response_col = col
                        break
                
                if response_col:
                    return matches.iloc[0][response_col]
        
        except Exception as e:
            pass
        
        return None
    
    def get_response(self, user_input):
        """Get response - from dataset if available, creative if not"""
        intent, confidence = self.predict_intent(user_input)
        
        # Try to find exact response from dataset
        if confidence > 0.5:
            dataset_response = self.find_dataset_response(intent)
            if dataset_response:
                return dataset_response, intent, confidence, "dataset"
        
        # If no dataset match, generate creative response (like ChatGPT)
        creative_response = self.generate_creative_response(user_input, intent)
        return creative_response, intent, confidence, "creative"
    
    def generate_creative_response(self, user_input, intent):
        """Generate creative, conversational response like ChatGPT"""
        lower_input = user_input.lower()
        
        # Order-related questions
        if any(word in lower_input for word in ['order', 'purchase', 'buy', 'where', 'status']):
            return "I'd be happy to help you with your order! To track your package or get specific details, could you share your order number? Once I have that, I can provide you with the most up-to-date information about your delivery status, expected arrival date, and any other details you need."
        
        # Return/Refund questions
        elif any(word in lower_input for word in ['return', 'refund', 'send back', 'exchange', 'wrong size']):
            return "No problem at all! We make returns easy. Our standard policy allows returns within 30 days of purchase for unused items. If you'd like to initiate a return or discuss your specific situation, I can guide you through the process. What exactly would you like to do - return, exchange, or get a refund?"
        
        # Shipping/Delivery questions
        elif any(word in lower_input for word in ['shipping', 'delivery', 'track', 'package', 'arrived', 'delivered']):
            return "I can definitely help with shipping questions! We offer multiple shipping options depending on your needs and location. If you're tracking a specific package, just provide your order number and I'll give you the latest updates. What would you like to know about shipping?"
        
        # Payment/Billing issues
        elif any(word in lower_input for word in ['price', 'cost', 'charge', 'pay', 'billing', 'invoice', 'charged twice', 'payment declined']):
            return "I understand billing questions can be concerning. Let me help clarify things for you. Whether it's about pricing, payment methods, invoice information, or a billing issue, I'm here to assist. Could you tell me more specifically what's going on?"
        
        # Account/Technical issues
        elif any(word in lower_input for word in ['account', 'password', 'login', 'email', 'sign up', 'reset', 'verify']):
            return "Technical account issues can be frustrating! I can help you with account access, password resets, email verification, and more. What's the issue you're experiencing? Is it a login problem, password reset, or something else?"
        
        # Discounts/Offers/Pricing
        elif any(word in lower_input for word in ['discount', 'coupon', 'code', 'promo', 'sale', 'offer', 'student']):
            return "Great question about discounts and offers! We have various promotions running, and we also offer discounts for students, bulk orders, and loyal customers. If you have a specific coupon code or want to know about current offers, I can help you figure out how to apply them or what deals are available."
        
        # Product-related
        elif any(word in lower_input for word in ['product', 'item', 'damaged', 'defective', 'broken', 'not working', 'quality']):
            return "I'm sorry to hear you're having an issue with your product. We take quality seriously and want to make things right. Could you describe what's happening? Whether it's damaged, defective, or not working as expected, we have solutions available to resolve this for you."
        
        # Shipping options/costs
        elif any(word in lower_input for word in ['how much', 'how long', 'express', 'standard', 'international']):
            return "I'd be glad to break down the shipping details for you! We offer several shipping options with different speeds and price points. If you let me know where you're shipping to and how quickly you need it, I can give you specific information about rates and delivery times."
        
        # General/Contact support
        elif any(word in lower_input for word in ['help', 'support', 'contact', 'speak', 'agent', 'representative']):
            return "Absolutely, I'm here to help! If you need to speak with someone from our support team directly, we're available through multiple channels. You can call us at 1-800-HELP-NOW (Mon-Fri 9AM-6PM EST), email support@company.com, or use our live chat. What can I assist you with right now?"
        
        # Default - engage conversationally
        else:
            return "That's a great question! I'm here to help with customer support inquiries. While that might not be something I have standard answers for, I'm happy to discuss it or point you in the right direction. Can you tell me a bit more about what you're looking for? That way I can better understand how to assist you."
    
    def get_faq(self):
        """Generate FAQ from dataset"""
        if self.dataset is None or len(self.dataset) == 0:
            return {}
        
        faqs = {}
        try:
            # Find relevant columns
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
                # Take first 10 rows for FAQ
                for idx, row in self.dataset.head(10).iterrows():
                    faqs[f"Q{idx+1}"] = {
                        'question': row[msg_col],
                        'answer': row[response_col]
                    }
        except Exception as e:
            pass
        
        return faqs

# ============= STREAMLIT UI =============
def main():
    st.set_page_config(
        page_title="Customer Support Bot",
        layout="wide",
        initial_sidebar_state="collapsed"
    )
    
    # Initialize session state
    if 'bot' not in st.session_state:
        st.session_state.bot = SupportBot()
    
    if 'messages' not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "Hello! I'm your customer support assistant. How can I help you today?"}
        ]
    
    # Sidebar - minimal
    with st.sidebar:
        page = st.radio("", ["Chat", "FAQ"])
    
    # ============= CHAT PAGE =============
    if page == "Chat":
        st.title("Customer Support")
        
        # Display messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        
        # User input
        user_input = st.chat_input("Ask your question...")
        
        if user_input:
            # Add user message
            st.session_state.messages.append({"role": "user", "content": user_input})
            with st.chat_message("user"):
                st.markdown(user_input)
            
            # Get bot response
            with st.chat_message("assistant"):
                response, intent, confidence, source = st.session_state.bot.get_response(user_input)
                st.markdown(response)
            
            # Add bot message
            st.session_state.messages.append({"role": "assistant", "content": response})
    
    # ============= FAQ PAGE =============
    elif page == "FAQ":
        st.title("Frequently Asked Questions")
        
        faq = st.session_state.bot.get_faq()
        
        if faq:
            for key, content in faq.items():
                with st.expander(f"{content['question']}"):
                    st.write(content['answer'])
        else:
            st.info("No FAQ data available. Please upload your CSV file.")

if __name__ == "__main__":
    main()