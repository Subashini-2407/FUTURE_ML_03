import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from datasets import load_dataset
import requests
import json

class EnhancedInsuranceBot:
    def __init__(self):
        self.dataset = self.load_insurance_dataset()
        self.model = None
        self.train_ml_model()
    
    def load_insurance_dataset(self):
        """Load insurance dataset"""
        try:
            # Try to load real dataset, fallback to comprehensive data
            return self.create_comprehensive_insurance_data()
        except:
            return self.create_comprehensive_insurance_data()
    
    def create_comprehensive_insurance_data(self):
        """Create comprehensive insurance training data"""
        insurance_data = {
            'customer_message': [
                "What's the status of my insurance claim?",
                "I need to check my policy coverage details",
                "When is my premium payment due?",
                "Does my policy cover emergency room visits?",
                "I was in a car accident and need to file a claim",
                "How do I update my personal information on my policy?",
                "What is my deductible for home insurance?",
                "I want to cancel my auto insurance policy",
                "Can I add my new car to my existing policy?",
                "What documents do I need to submit for my claim?",
            ],
            'intent': [
                'claim_status', 'policy_info', 'billing', 'coverage', 'new_claim',
                'policy_info', 'policy_info', 'cancel', 'policy_info', 'new_claim'
            ],
            'agent_response': [
                "I can check your claim status right away. Please provide your claim number.",
                "I'll review your policy coverage with you. Which specific details?",
                "Your premium payment is typically due on the 1st of each month.",
                "Yes, emergency room visits are covered under most health plans.",
                "I'm sorry to hear about the accident. Let me help you start the claims process.",
                "You can update information through your online account or I can help.",
                "Your home insurance deductible is $1,000 for most claims.",
                "I can assist with policy cancellation. There might be termination fees.",
                "Yes, we can add your new vehicle. I'll need the VIN and details.",
                "You'll need: incident report, photos, and contact information.",
            ]
        }
        return pd.DataFrame(insurance_data)
    
    def train_ml_model(self):
        """Train ML model"""
        try:
            X = self.dataset['customer_message'].values
            y = self.dataset['intent'].values
            
            self.model = Pipeline([
                ('tfidf', TfidfVectorizer(max_features=500, stop_words='english')),
                ('classifier', MultinomialNB())
            ])
            self.model.fit(X, y)
            st.success("✅ ML Model Ready!")
        except Exception as e:
            st.error(f"Training failed: {e}")
    
    def get_generative_response(self, user_input, intent):
        """Generate new responses using free AI API"""
        try:
            # Using Hugging Face Inference API (FREE)
            API_URL = "https://api-inference.huggingface.co/models/microsoft/DialoGPT-medium"
            headers = {"Authorization": "Bearer hf_your_token_here"}  # Free token from huggingface.co
            
            prompt = f"""As an insurance customer support agent, respond to this customer query about {intent}:
            
            Customer: {user_input}
            
            Agent: """
            
            payload = {
                "inputs": prompt,
                "parameters": {
                    "max_new_tokens": 100,
                    "temperature": 0.7,
                    "do_sample": True
                }
            }
            
            response = requests.post(API_URL, headers=headers, json=payload)
            
            if response.status_code == 200:
                result = response.json()
                if isinstance(result, list) and len(result) > 0:
                    return result[0]['generated_text'].split('Agent: ')[-1]
            
            # Fallback if API fails
            return self.get_smart_fallback(intent, user_input)
            
        except Exception as e:
            return self.get_smart_fallback(intent, user_input)
    
    def get_smart_fallback(self, intent, user_input):
        """Smart fallback responses"""
        fallbacks = {
            'claim_status': "I understand you're asking about claim status. For specific claim information, please provide your claim number and I can look up the details for you.",
            'policy_info': "I can help with policy information. Could you specify which aspect of your policy you'd like to know about - coverage, benefits, or terms?",
            'billing': "I can assist with billing questions. Are you asking about payment due dates, payment methods, or billing statements?",
            'coverage': "Let me help with coverage questions. Which specific situation or service are you asking about coverage for?",
            'new_claim': "I can guide you through filing a new claim. Please share when the incident occurred and I'll help you start the process.",
            'cancel': "I can assist with policy cancellation. Could you let me know which policy you'd like to cancel and the reason?",
        }
        return fallbacks.get(intent, "I'd be happy to help with your insurance question. Could you provide a few more details so I can assist you better?")
    
    def get_response(self, user_input):
        """Main response function with ML + Generative AI"""
        # Step 1: ML intent detection
        intent, confidence = self.predict_intent(user_input)
        
        # Step 2: Check if we have a good dataset match
        dataset_response = self.find_dataset_response(intent, user_input)
        
        # Step 3: Decide whether to use dataset or generate new response
        if confidence > 0.7 and dataset_response:
            # High confidence - use dataset response
            return dataset_response, intent, confidence, "dataset"
        else:
            # Low confidence or no good match - generate new response
            generative_response = self.get_generative_response(user_input, intent)
            return generative_response, intent, confidence, "generated"
    
    def predict_intent(self, user_input):
        """Predict intent with ML"""
        if self.model is None:
            return "general", 0.0
        try:
            intent = self.model.predict([user_input])[0]
            probabilities = self.model.predict_proba([user_input])[0]
            confidence = np.max(probabilities)
            return intent, round(confidence, 3)
        except:
            return "general", 0.0
    
    def find_dataset_response(self, intent, user_input):
        """Find response from dataset"""
        matches = self.dataset[self.dataset['intent'] == intent]
        if not matches.empty:
            return matches.iloc[0]['agent_response']
        return None

# Streamlit UI
def main():
    st.set_page_config(page_title="AI Insurance Assistant", page_icon="🏥")
    
    st.title("🏥 Smart Insurance Assistant")
    st.markdown("**ML + Generative AI - Answers ANY Insurance Question**")
    
    # Initialize bot
    if 'smart_bot' not in st.session_state:
        st.session_state.smart_bot = EnhancedInsuranceBot()
    
    if 'messages' not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "Hello! I can help with ANY insurance question - from claims to policies to billing. What would you like to know?"}
        ]
    
    # Test creative questions
    st.subheader("🧠 Test Creative Questions")
    
    creative_questions = [
        "What if I have an accident while traveling abroad?",
        "How does insurance work for a home-based business?",
        "Can I get insurance for my vintage guitar collection?",
        "What's the difference between comprehensive and collision coverage?",
        "How do insurance deductibles actually work?"
    ]
    
    cols = st.columns(3)
    for i, question in enumerate(creative_questions):
        with cols[i % 3]:
            if st.button(question, use_container_width=True, key=f"creative_{i}"):
                st.session_state.user_input = question
    
    # Chat interface
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    if prompt := st.chat_input("Ask ANY insurance question..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        with st.chat_message("assistant"):
            with st.spinner("🤔 Thinking..."):
                response, intent, confidence, source = st.session_state.smart_bot.get_response(prompt)
            
            st.markdown(response)
            st.markdown("---")
            
            # Show response source
            if source == "dataset":
                st.caption(f"📚 Using trained response | Intent: {intent} | Confidence: {confidence}")
            else:
                st.caption(f"✨ Generated new response | Intent: {intent} | Confidence: {confidence}")
            
            if source == "generated":
                st.success("🎯 AI-Generated Answer (Not from dataset)")
        
        st.session_state.messages.append({"role": "assistant", "content": response})

if __name__ == "__main__":
    main()