import os
import numpy as np
import re
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import argparse
import pandas as pd
from textblob import TextBlob
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.special import expit

# Load ML model & scaler
ML_MODEL_PATH = "intimacy_ml_model.pkl"
SCALER_PATH = "scaler.pkl"

def load_or_train_ml_model():
    if os.path.exists(ML_MODEL_PATH) and os.path.exists(SCALER_PATH):
        model = joblib.load(ML_MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
    else:
        X_sample = np.random.rand(100, 6)
        y_sample = np.random.rand(100) * 10
        scaler = StandardScaler()
        X_sample = scaler.fit_transform(X_sample)
        model = LinearRegression()
        model.fit(X_sample, y_sample)
        joblib.dump(model, ML_MODEL_PATH)
        joblib.dump(scaler, SCALER_PATH)
    return model, scaler

ml_model, scaler = load_or_train_ml_model()
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
sentiment_analyzer = SentimentIntensityAnalyzer()

# Load RoBERTa model for proxy intimacy score
MODEL_NAME = "roberta-base"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
roberta_model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

def calculate_roberta_intimacy(text):
    inputs = tokenizer(str(text)[:512], return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = roberta_model(**inputs)
    scores = expit(outputs.logits.numpy()[0])
    return float(scores[1] - scores[0])

# Metric functions
def analyze_hedging_behavior(text):
    uncertainty_hedges = ["may", "might", "perhaps", "possibly", "probably", "seem", "appear"]
    politeness_hedges = ["kind of", "sort of", "a bit", "a little", "just", "somewhat"]
    protective_hedges = ["I think", "I believe", "in my opinion", "I feel", "I guess"]
    uncertainty_count = sum(len(re.findall(r'\b' + re.escape(term) + r'\b', text.lower())) for term in uncertainty_hedges)
    politeness_count = sum(len(re.findall(re.escape(term), text.lower())) for term in politeness_hedges)
    protective_count = sum(len(re.findall(re.escape(term), text.lower())) for term in protective_hedges)
    hedging_score = uncertainty_count * 0.3 + politeness_count * 0.2 - protective_count * 0.1
    words = len(re.findall(r'\b\w+\b', text))
    normalized_score = hedging_score / (words / 20) if words else 0
    return min(abs(normalized_score), 5)

def get_pronoun_usage(text):
    first_person_singular = ["i", "me", "my", "mine", "myself"]
    first_person_plural = ["we", "us", "our", "ours", "ourselves"]
    second_person = ["you", "your", "yours", "yourself", "yourselves"]
    words = re.findall(r'\b\w+\b', text.lower())
    word_count = len(words) if words else 1
    singular_ratio = sum(1 for word in words if word in first_person_singular) / word_count
    plural_ratio = sum(1 for word in words if word in first_person_plural) / word_count
    second_ratio = sum(1 for word in words if word in second_person) / word_count
    return {
        "first_singular_ratio": singular_ratio,
        "first_plural_ratio": plural_ratio,
        "second_person_ratio": second_ratio,
        "pronoun_score": singular_ratio * 1.5 + plural_ratio * 1.2 - second_ratio * 0.5
    }

def measure_self_disclosure(text):
    personal_revelation = ["feel", "think", "believe", "afraid", "worry", "hope", "dream", "struggle", "experience", "remember", "secret", "confess", "admit"]
    words = re.findall(r'\b\w+\b', text.lower())
    disclosure_count = sum(1 for word in words if word in personal_revelation)
    personal_structures = len(re.findall(r'\bI\s+(am|was|have been|feel|felt|think|thought)\b', text, re.IGNORECASE))
    word_count = len(words) if words else 1
    disclosure_score = (disclosure_count + personal_structures * 1.5) / word_count * 10
    return min(disclosure_score, 10)

def calculate_emotional_intensity(text):
    vader_scores = sentiment_analyzer.polarity_scores(text)
    textblob_polarity = TextBlob(text).sentiment.polarity
    textblob_subjectivity = TextBlob(text).sentiment.subjectivity
    emotion_words = ["love", "hate", "fear", "angry", "sad", "happy", "excited", "anxious", "depressed", "thrilled", "terrified", "overwhelmed", "passionate", "hurt"]
    words = re.findall(r'\b\w+\b', text.lower())
    emotion_word_count = sum(1 for word in words if word in emotion_words)
    intensity_score = (abs(vader_scores["compound"]) * 0.4 + abs(textblob_polarity) * 0.3 + textblob_subjectivity * 0.2 + min(emotion_word_count / 10, 1) * 0.1) * 10
    return min(intensity_score, 10)

# def assess_content_intimacy(text):
#     # TODO
#     # remove casual/personal
#     # calculate word vectors for intimate + very intimate, not just bag of words
#     intimate_topics = ["family", "relationship", "dating", "marriage", "divorce", "health"]
#     very_intimate_topics = ["secret", "fear", "sexuality", "trauma", "insecurity", "failure", "regret", "shame", "addiction", "mental health", "therapy"]
#     words = re.findall(r'\b\w+\b', text.lower())
#     intimate_score = sum(3 for word in words if word in intimate_topics)
#     very_intimate_score = sum(4 for word in words if word in very_intimate_topics)
#     total_score = intimate_score + very_intimate_score
#     total_keywords = intimate_score/3 + very_intimate_score/4
#     return min((total_score / (total_keywords or 1)) * 2.5, 10)

# def analyze_sentiment_for_intimacy(text):
#     vader_scores = sentiment_analyzer.polarity_scores(text)
#     textblob_polarity = TextBlob(text).sentiment.polarity
#     combined_polarity = vader_scores["compound"] * 0.6 + textblob_polarity * 0.4
#     sentiment_magnitude = abs(combined_polarity)
#     valence_factor = 1.0 if combined_polarity >= 0 else 1.2
#     return sentiment_magnitude * valence_factor * 5

def assess_content_intimacy(text):
    # --- Lazy load GloVe embeddings ---
    if not hasattr(assess_content_intimacy, "glove_vectors"):
        print("Loading GloVe vectors...")
        assess_content_intimacy.glove_vectors = {}
        with open('glove.6B.100d.txt', 'r', encoding='utf8') as f:
            for line in f:
                parts = line.strip().split()
                word = parts[0]
                vector = np.array(parts[1:], dtype='float32')
                assess_content_intimacy.glove_vectors[word] = vector

    glove_vectors = assess_content_intimacy.glove_vectors

    intimate_topics = ["family", "relationship", "dating", "marriage", "divorce", "health"]
    very_intimate_topics = ["secret", "fear", "sexuality", "trauma", "insecurity", "failure", "regret", "shame", "addiction", "mental", "therapy"]

    def avg_vec(words):
        vecs = [glove_vectors[w] for w in words if w in glove_vectors]
        return np.mean(vecs, axis=0) if vecs else np.zeros(100)

    intimate_vec = avg_vec(intimate_topics).reshape(1, -1)
    very_intimate_vec = avg_vec(very_intimate_topics).reshape(1, -1)

    # --- Tokenize and score input text ---
    words = re.findall(r'\b\w+\b', text.lower())
    total_score = 0
    matched_words = 0

    for word in words:
        if word in glove_vectors:
            vec = glove_vectors[word].reshape(1, -1)
            sim_intimate = cosine_similarity(vec, intimate_vec)[0][0]
            sim_very_intimate = cosine_similarity(vec, very_intimate_vec)[0][0]
            total_score += sim_intimate * 3 + sim_very_intimate * 4
            matched_words += 1

    if matched_words == 0:
        return 0.0

    # Normalize score to 0–10 scale
    score = min((total_score / matched_words) * 2.5, 10)
    return round(score, 2)

def get_all_intimacy_metrics(text: str) -> dict:
    if not isinstance(text, str) or not text.strip():
        return dict.fromkeys([
            "hedging_score", "pronoun_score", "self_disclosure_score",
            "emotional_intensity", "content_intimacy", "sentiment_intimacy", "roberta_intimacy_score"
        ], 0.0)

    pronoun_data = get_pronoun_usage(text)

    return {
        "hedging_score": analyze_hedging_behavior(text),
        "pronoun_score": pronoun_data["pronoun_score"],
        "self_disclosure_score": measure_self_disclosure(text),
        "emotional_intensity": calculate_emotional_intensity(text),
        "content_intimacy": assess_content_intimacy(text),
        "sentiment_intimacy": analyze_sentiment_for_intimacy(text),
        "roberta_intimacy_score": calculate_roberta_intimacy(text)
    }

# Main script entry
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate intimacy metrics for ALL columns in a CSV.")
    parser.add_argument("csv_file", help="Path to the CSV file.")
    args = parser.parse_args()

    df = pd.read_csv(args.csv_file)
    for col in df.columns:
        print(f"Processing column: {col}")
        for metric in [
            "hedging_score", "pronoun_score", "self_disclosure_score",
            "emotional_intensity", "content_intimacy", "sentiment_intimacy", "roberta_intimacy_score"
        ]:
            df[f"{col}_{metric}"] = None

        for idx, value in df[col].items():
            metrics = get_all_intimacy_metrics(value)
            for metric_name, metric_value in metrics.items():
                df.at[idx, f"{col}_{metric_name}"] = metric_value

    output_file = args.csv_file.replace(".csv", "_with_all_metrics.csv")
    df.to_csv(output_file, index=False)
    print(f"Saved all-column intimacy metrics to {output_file}")
