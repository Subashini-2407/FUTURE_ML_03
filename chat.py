import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import requests
import json
from datetime import datetime
import os

# ============= CONFIGURATION =============
class Config:
    # CSV Dataset Path - CHANGE THIS TO YOUR CSV FILE
    CSV_FILE_PATH = "customer_support_dataset.csv"
    
    # Optional: HuggingFace Token for generative AI
    HUGGINGFACE_TOKEN = None  # Set from Streamlit Secrets in production

# ============= CHATBOT CLASS =============
class EnhancedSupportBot:
    def __init__(self):
        self.dataset = self.load_dataset()
        self.model = None
        self.train_ml_model()
        self.conversation_history = []
    
    def load_dataset(self):
        """Load CSV dataset with error handling"""
        try:
            # Try to load from CSV file
            if os.path.exists(Config.CSV_FILE_PATH):
                df = pd.read_csv(Config.CSV_FILE_PATH)
                st.success(f"✅ Loaded {len(df)} records from {Config.CSV_FILE_PATH}")
                return df
            else:
                st.warning(f"⚠️ CSV file not found at {Config.CSV_FILE_PATH}")
                st.info("Using default dataset instead. Upload your CSV to use custom data.")
                return self.create_default_dataset()
        except Exception as e:
            st.error(f"❌ Error loading CSV: {e}")
            st.info("Using default dataset instead.")
            return self.create_default_dataset()
    
    def create_default_dataset(self):
        """Create default dataset if CSV not found"""
        data = {
            'customer_message': [
                "What's the status of my order?",
                "How to return an item?",
                "What's the shipping cost?",
                "Cancel my order",
                "Track my package",
                "What's your refund policy?",
                "How do I contact support?",
                "Product arrived damaged",
                "Can I change my address?",
                "Payment not going through"
            ],
            'intent': [
                'order_status', 'returns', 'shipping', 'cancel_order',
                'order_status', 'refund_policy', 'contact', 'complaint',
                'order_update', 'billing'
            ],
            'agent_response': [
                "Your order is being processed. Check your tracking number.",
                "Returns accepted within 30 days. Start your return here.",
                "Standard: $5.99 | Express: $12.99 | Free over $50",
                "I can help cancel your order. Provide your order number.",
                "Track using the tracking number sent to your email.",
                "30-day money-back guarantee applies.",
                "Contact us at support@company.com or 1-800-SUPPORT",
                "We're sorry! Send photos and we'll send a replacement.",
                "Address changes possible before shipping.",
                "Try a different payment method or contact your bank."
            ]
        }
        return pd.DataFrame(data)
    
    def train_ml_model(self):
        """Train ML model with proper error handling"""
        try:
            if self.dataset is None or len(self.dataset) == 0:
                st.error("❌ No data to train model")
                return
            
            # Check required columns
            required_cols = ['customer_message', 'intent', 'agent_response']
            missing = [col for col in required_cols if col not in self.dataset.columns]
            
            if missing:
                st.error(f"❌ CSV missing columns: {missing}")
                st.info(f"Your CSV must have: {required_cols}")
                return
            
            X = self.dataset['customer_message'].values
            y = self.dataset['intent'].values
            
            self.model = Pipeline([
                ('tfidf', TfidfVectorizer(max_features=500, stop_words='english')),
                ('classifier', MultinomialNB())
            ])
            self.model.fit(X, y)
            st.success("✅ ML Model Trained Successfully!")
            
        except Exception as e:
            st.error(f"❌ Training failed: {e}")
    
    def predict_intent(self, user_input):
        """Predict intent with confidence"""
        if self.model is None:
            return "general", 0.0
        
        try:
            intent = self.model.predict([user_input])[0]
            confidence = np.max(self.model.predict_proba([user_input]))
            return intent, round(confidence, 3)
        except:
            return "general", 0.0
    
    def find_dataset_response(self, intent):
        """Find response from dataset"""
        matches = self.dataset[self.dataset['intent'] == intent]
        if not matches.empty:
            return matches.iloc[0]['agent_response']
        return None
    
    def get_smart_fallback(self, intent, user_input):
        """Smart fallback responses"""
        fallbacks = {
            'order_status': "I can check your order status. Please provide your order number.",
            'returns': "Our 30-day return policy allows most items. What would you like to return?",
            'shipping': "We offer standard and express shipping. What's your location?",
            'billing': "I can help with billing issues. What's the problem?",
            'contact': "You can reach us at support@company.com or call 1-800-SUPPORT",
            'complaint': "We're sorry to hear that! Tell me more and we'll make it right.",
        }
        return fallbacks.get(intent, "I'd be happy to help! Could you provide more details?")
    
    def get_generative_response(self, user_input, intent):
        """Generate response using HuggingFace API (optional)"""
        try:
            if not Config.HUGGINGFACE_TOKEN:
                return None
            
            API_URL = "https://api-inference.huggingface.co/models/microsoft/DialoGPT-medium"
            headers = {"Authorization": f"Bearer {Config.HUGGINGFACE_TOKEN}"}
            
            prompt = f"""As a customer support agent, respond to: {user_input}
            Keep response under 100 words."""
            
            payload = {
                "inputs": prompt,
                "parameters": {
                    "max_new_tokens": 100,
                    "temperature": 0.7,
                    "do_sample": True
                }
            }
            
            response = requests.post(API_URL, headers=headers, json=payload, timeout=5)
            
            if response.status_code == 200:
                result = response.json()
                if isinstance(result, list) and len(result) > 0:
                    return result[0].get('generated_text', None)
            
            return None
        except:
            return None
    
    def get_response(self, user_input):
        """Main response function"""
        # Step 1: Predict intent
        intent, confidence = self.predict_intent(user_input)
        
        # Step 2: Try to find dataset response
        dataset_response = self.find_dataset_response(intent)
        
        # Step 3: Decide response source
        if confidence > 0.6 and dataset_response:
            response = dataset_response
            source = "dataset"
        else:
            # Try generative AI if available
            gpt_response = self.get_generative_response(user_input, intent)
            if gpt_response:
                response = gpt_response
                source = "generative"
            else:
                response = self.get_smart_fallback(intent, user_input)
                source = "fallback"
        
        # Store in history
        self.conversation_history.append({
            'timestamp': datetime.now(),
            'user': user_input,
            'bot': response,
            'intent': intent,
            'confidence': confidence,
            'source': source
        })
        
        return response, intent, confidence, source
    
    def get_faq(self):
        """Generate FAQ from dataset"""
        faqs = {}
        for intent in self.dataset['intent'].unique():
            sample = self.dataset[self.dataset['intent'] == intent].iloc[0]
            faqs[intent] = {
                'question': sample['customer_message'],
                'answer': sample['agent_response']
            }
        return faqs
    
    def get_analytics(self):
        """Get conversation analytics"""
        if not self.conversation_history:
            return None
        return pd.DataFrame(self.conversation_history)

# ============= STREAMLIT UI =============
def main():
    st.set_page_config(
        page_title="🚀 AI Customer Support Bot",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Initialize session state
    if 'bot' not in st.session_state:
        st.session_state.bot = EnhancedSupportBot()
    
    if 'messages' not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "👋 Hello! I'm your AI Customer Support Assistant. How can I help you today?"}
        ]
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        page = st.radio("Choose Page:", [
            "💬 Chat",
            "❓ FAQ",
            "📊 Analytics",
            "📁 Upload CSV",
            "ℹ️ About"
        ])
        
        st.divider()
        st.write("**Dataset Status:**")
        st.write(f"- Records: {len(st.session_state.bot.dataset)}")
        st.write(f"- Intents: {st.session_state.bot.dataset['intent'].nunique()}")
        st.write(f"- Model: {'✅ Trained' if st.session_state.bot.model else '❌ Not trained'}")
    
    # ============= CHAT PAGE =============
    if page == "💬 Chat":
        st.title("💬 Customer Support Chat")
        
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
                with st.spinner("🤔 Thinking..."):
                    response, intent, confidence, source = st.session_state.bot.get_response(user_input)
                
                st.markdown(response)
                
                # Show metadata
                col1, col2, col3 = st.columns(3)
                col1.metric("Confidence", f"{confidence*100:.1f}%")
                col2.metric("Intent", intent)
                col3.metric("Source", source.upper())
            
            # Add bot message
            st.session_state.messages.append({"role": "assistant", "content": response})
    
    # ============= FAQ PAGE =============
    elif page == "❓ FAQ":
        st.title("❓ Frequently Asked Questions")
        
        faq = st.session_state.bot.get_faq()
        
        if faq:
            for intent, content in faq.items():
                with st.expander(f"**{intent.upper().replace('_', ' ')}**"):
                    st.write(f"**Q:** {content['question']}")
                    st.write(f"**A:** {content['answer']}")
        else:
            st.info("No FAQs available")
    
    # ============= ANALYTICS PAGE =============
    elif page == "📊 Analytics":
        st.title("📊 Analytics Dashboard")
        
        analytics = st.session_state.bot.get_analytics()
        
        if analytics is not None and len(analytics) > 0:
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Chats", len(analytics))
            col2.metric("Avg Confidence", f"{analytics['confidence'].mean()*100:.1f}%")
            col3.metric("Dataset Hit %", f"{(analytics['source']=='dataset').sum()/len(analytics)*100:.1f}%")
            
            st.divider()
            
            st.write("**Intent Distribution**")
            st.bar_chart(analytics['intent'].value_counts())
            
            st.write("**Source Distribution**")
            st.pie_chart(analytics['source'].value_counts())
            
            st.divider()
            
            st.write("**Full History**")
            st.dataframe(analytics[['timestamp', 'user', 'intent', 'confidence', 'source']], use_container_width=True)
            
            # Export
            csv = analytics.to_csv(index=False)
            st.download_button("📥 Download CSV", csv, "analytics.csv", "text/csv")
        else:
            st.info("No conversations yet")
    
    # ============= UPLOAD CSV PAGE =============
    elif page == "📁 Upload CSV":
        st.title("📁 Upload Your Dataset")
        
        st.info("Upload your CSV file with columns: `customer_message`, `intent`, `agent_response`")
        
        uploaded_file = st.file_uploader("Choose CSV file", type=['csv'])
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                
                st.success(f"✅ File loaded! {len(df)} rows")
                
                # Show preview
                st.write("**Preview:**")
                st.dataframe(df.head(), use_container_width=True)
                
                # Check columns
                required_cols = ['customer_message', 'intent', 'agent_response']
                if all(col in df.columns for col in required_cols):
                    st.success("✅ All required columns found!")
                    
                    if st.button("Use This Dataset"):
                        # Save the file
                        df.to_csv(Config.CSV_FILE_PATH, index=False)
                        st.success(f"✅ Dataset saved as {Config.CSV_FILE_PATH}")
                        st.info("Refresh the page to reload the chatbot with new data")
                else:
                    st.error(f"❌ Missing columns: {set(required_cols) - set(df.columns)}")
            
            except Exception as e:
                st.error(f"❌ Error: {e}")
        
        # Show example format
        st.divider()
        st.write("**Example CSV Format:**")
        example_data = {
            'customer_message': [
                'Where is my order?',
                'How to return?',
                'Shipping cost?'
            ],
            'intent': ['order_status', 'returns', 'shipping'],
            'agent_response': [
                'Check your tracking number',
                '30-day policy applies',
                'Free over $50'
            ]
        }
        st.dataframe(pd.DataFrame(example_data), use_container_width=True)
        
        # Download template
        template_df = pd.DataFrame(example_data)
        csv_template = template_df.to_csv(index=False)
        st.download_button(
            "📥 Download Template",
            csv_template,
            "template.csv",
            "text/csv"
        )
    
    # ============= ABOUT PAGE =============
    elif page == "ℹ️ About":
        st.title("ℹ️ About This Chatbot")
        
        st.markdown("""
        ### 🚀 Features
        - **ML-Powered NLP:** Intent recognition using scikit-learn
        - **CSV-Based:** Load your own customer support Q&A data
        - **Multi-Source Responses:** Dataset, generative AI, or smart fallback
        - **Real-time Analytics:** Track all conversations
        - **FAQ Generator:** Auto-generate FAQs from your data
        - **Easy Deployment:** Ready for Streamlit Cloud, Heroku, AWS, etc.
        
        ### 🛠️ Technologies
        - **Streamlit:** Web UI
        - **scikit-learn:** Machine Learning
        - **Pandas:** Data processing
        - **HuggingFace:** Generative AI (optional)
        
        ### 📊 How It Works
        1. Load CSV dataset with customer Q&A pairs
        2. Train ML model to recognize intents
        3. Match user queries to intents
        4. Return appropriate responses
        5. Track analytics and improve
        
        ### 🚀 Deploy to Production
        
        **Streamlit Cloud (FREE):**
        - Push code to GitHub
        - Connect to Streamlit Cloud
        - Your app is live!
        
        **Heroku (Paid):**
        - Create `requirements.txt`
        - Create `Procfile`
        - Deploy via `git push heroku main`
        
        ### 📝 Setup
        1. Create `customer_support_dataset.csv` with your data
        2. Upload via "📁 Upload CSV" page
        3. Or run: `python streamlit run app.py`
        """)

if __name__ == "__main__":
    main()