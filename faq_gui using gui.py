# final_faq_chatbot.py — FAQ Chatbot GUI (hardcoded questions + modern UI)

import string
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import tkinter as tk
from tkinter import scrolledtext, ttk

# -----------------------------
# Ensure NLTK resources
# -----------------------------
required_resources = [
    ("tokenizers/punkt", "punkt"),
    ("corpora/stopwords", "stopwords"),
]
for res_path, res_name in required_resources:
    try:
        nltk.data.find(res_path)
    except LookupError:
        nltk.download(res_name)

# -----------------------------
# Preprocessing
# -----------------------------
def preprocess(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    tokens = nltk.word_tokenize(text)
    sw = set(stopwords.words("english"))
    tokens = [w for w in tokens if w and w not in sw]
    return " ".join(tokens).strip()

# -----------------------------
# Hardcoded FAQs
# -----------------------------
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

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(faqs["processed"])

# -----------------------------
# Chatbot logic
# -----------------------------
def best_match_answer(user_text: str):
    user_proc = preprocess(user_text)
    if not user_proc:
        user_proc = user_text.lower().strip()
    user_vec = vectorizer.transform([user_proc])
    similarity = cosine_similarity(user_vec, X)
    idx = int(similarity.argmax())
    score = float(similarity[0][idx])
    answer = faqs.iloc[idx]["answer"]
    best_q = faqs.iloc[idx]["question"]
    return answer, score, best_q

# -----------------------------
# GUI App
# -----------------------------
class FAQApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("🤖 FAQ Chatbot")
        self.geometry("650x600")
        self.minsize(650, 600)

        # Theme colors
        self.bg = "#111318"
        self.card = "#181b22"
        self.txt = "#e7e7e7"
        self.accent = "#5b9cff"
        self.configure(bg=self.bg)

        # Styles
        style = ttk.Style()
        style.theme_use("default")
        style.configure("TFrame", background=self.bg)
        style.configure("Card.TFrame", background=self.card)
        style.configure("TLabel", background=self.bg, foreground=self.txt, font=("Segoe UI", 11))
        style.configure("Title.TLabel", font=("Segoe UI", 16, "bold"), foreground=self.accent)
        style.configure("Hint.TLabel", foreground="#a7a7a7")
        style.configure("TButton", font=("Segoe UI", 11), padding=8)

        # Build UI
        self._build_ui()

        # Greeting
        self._add_chat("Chatbot: Hi! Ask me anything from the FAQs. 😊\n")

    def _build_ui(self):
        top = ttk.Frame(self)
        top.pack(fill="x", padx=16, pady=(16, 8))
        ttk.Label(top, text="🤖 FAQ Chatbot", style="Title.TLabel").pack(anchor="w")
        ttk.Label(top, text="Type a question and press Enter or click Ask.", style="Hint.TLabel").pack(anchor="w", pady=(2, 0))

        # Chat display
        self.chat_display = scrolledtext.ScrolledText(self, wrap=tk.WORD, state='disabled', width=70, height=15,
                                                      bg=self.card, fg=self.txt, insertbackground=self.txt,
                                                      font=("Segoe UI", 11))
        self.chat_display.pack(padx=16, pady=(0, 10), fill="both", expand=True)

        # Input + buttons
        bottom = ttk.Frame(self)
        bottom.pack(fill="x", padx=16, pady=(0, 16))
        self.user_input = tk.Entry(bottom, width=50, font=("Segoe UI", 11))
        self.user_input.pack(side=tk.LEFT, fill="x", expand=True, padx=(0, 8))
        ask_btn = ttk.Button(bottom, text="Ask", command=self.ask_question)
        ask_btn.pack(side=tk.RIGHT)

        self.user_input.bind("<Return>", lambda e: self.ask_question())

    def ask_question(self):
        question = self.user_input.get().strip()
        if not question:
            return
        self._add_chat(f"You: {question}")

        # Get answer
        answer, score, best_q = best_match_answer(question)

        # Threshold check
        threshold = 0.2
        if len(question.split()) <= 2:
            threshold = 0.25

        if score >= threshold:
            reply = answer
        else:
            reply = f"Sorry, I’m not sure. Did you mean: “{best_q}”?\n\nAnswer: {answer}"

        self._add_chat(f"Chatbot: {reply}\n")
        self.user_input.delete(0, tk.END)

    def _add_chat(self, text: str):
        self.chat_display.config(state='normal')
        self.chat_display.insert(tk.END, text + "\n")
        self.chat_display.config(state='disabled')
        self.chat_display.see(tk.END)

# -----------------------------
# Run
# -----------------------------
if __name__ == "__main__":
    app = FAQApp()
    app.mainloop()
