import streamlit as st
import pickle

# Load the saved model and vectorizer
tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
model = pickle.load(open('model.pkl', 'rb'))

# App title
st.title("📧 Email / Message Spam Classifier")

st.write("Enter a message or email below to check if it’s spam or not:")

# User input
input_sms = st.text_area("Enter your message here")

if st.button("Check"):
    if input_sms.strip() == "":
        st.warning("⚠️ Please enter a message before checking.")
    else:
        # Preprocess and predict
        transformed_input = tfidf.transform([input_sms])
        result = model.predict(transformed_input)[0]

        # Display result
        if result == 1:
            st.error("🚨 This message is **SPAM**!")
        else:
            st.success("✅ This message is **NOT SPAM**.")
