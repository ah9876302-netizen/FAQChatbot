import nltk
import string
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download nltk data (first time only)
nltk.download("punkt")
nltk.download("stopwords")

from nltk.corpus import stopwords

# --- Preprocessing function ---
def preprocess(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    tokens = nltk.word_tokenize(text)
    tokens = [w for w in tokens if w not in stopwords.words("english")]
    return " ".join(tokens)

# --- Hardcoded FAQs (instead of CSV) ---
faq_data = {
    "question": [
        "What is your name?",
        "How can I reset my password?",
        "What is the contact email?",
        "How do I create an account?",
        "Where can I find the pricing?",
        "How do I delete my account?",
        "What services do you provide?",
        "Can I speak to human support?",
        "What payment methods do you accept?",
        "How do I update my profile?"
    ],
    "answer": [
        "I am your FAQ chatbot.",
        "Go to settings and click 'Reset Password'.",
        "You can contact us at support@example.com.",
        "Click the 'Sign Up' button on the homepage and fill in your details.",
        "You can view pricing on the Pricing page of our website.",
        "Go to account settings and choose 'Delete Account'.",
        "We provide customer support and automated assistance.",
        "Yes, please email us at support@example.com for human help.",
        "We accept credit cards, PayPal, and bank transfers.",
        "Go to your profile page and click 'Edit Profile'."
    ]
}

faqs = pd.DataFrame(faq_data)
faqs["processed"] = faqs["question"].apply(preprocess)

# --- Vectorize ---
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(faqs["processed"])

print("🤖 FAQ Chatbot (type 'exit' to quit)\n")

while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit", "bye"]:
        print("Chatbot: Goodbye 👋")
        break

    user_processed = preprocess(user_input)
    user_vec = vectorizer.transform([user_processed])
    similarity = cosine_similarity(user_vec, X)

    idx = similarity.argmax()
    score = similarity[0][idx]

    if score > 0.2:  # threshold
        print(f"Chatbot: {faqs.iloc[idx]['answer']} (match={score:.2f})")
    else:
        print("Chatbot: Sorry, I don’t know the answer. Please check with the team.")

# Keep the window open after the chatbot ends
input("Press Enter to exit...")
