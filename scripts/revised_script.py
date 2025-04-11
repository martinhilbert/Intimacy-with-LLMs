import os
import numpy as np
import re
import joblib
import json
import argparse
import pandas as pd
from collections import Counter
from sentence_transformers import SentenceTransformer, util
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import argparse
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


# Model and Scaler Paths
ML_MODEL_PATH = "intimacy_ml_model.pkl"
SCALER_PATH = "scaler.pkl"

# Load or Train ML Model
def load_or_train_ml_model():
    if os.path.exists(ML_MODEL_PATH) and os.path.exists(SCALER_PATH):
        model = joblib.load(ML_MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
    else:
        X_sample = np.random.rand(100, 6)  # Six features now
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

# get hedging - change to account for 3 categories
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
    
    return min(abs(normalized_score), 5)  # Scale and cap

# get pronoun usage
def get_pronoun_usage(text):
    first_person_singular = ["i", "me", "my", "mine", "myself"]
    first_person_plural = ["we", "us", "our", "ours", "ourselves"]
    second_person = ["you", "your", "yours", "yourself", "yourselves"]
    
    words = re.findall(r'\b\w+\b', text.lower())
    word_count = len(words) if words else 1
    
    singular_ratio = sum(1 for word in words if word in first_person_singular) / word_count
    plural_ratio = sum(1 for word in words if word in first_person_plural) / word_count
    second_ratio = sum(1 for word in words if word in second_person) / word_count
    
    # Weight based on research - "I" words strongly correlate with self-disclosure
    return {
        "first_singular_ratio": singular_ratio,
        "first_plural_ratio": plural_ratio,
        "second_person_ratio": second_ratio,
        "pronoun_score": singular_ratio * 1.5 + plural_ratio * 1.2 - second_ratio * 0.5
    }

# new metric – quantitative measure of self-disclosure
def measure_self_disclosure(text):
    personal_revelation = ["feel", "think", "believe", "afraid", "worry", "hope", "dream", 
                          "struggle", "experience", "remember", "secret", "confess", "admit"]
    
    words = re.findall(r'\b\w+\b', text.lower())
    disclosure_count = sum(1 for word in words if word in personal_revelation)
    
    personal_structures = len(re.findall(r'\bI\s+(am|was|have been|feel|felt|think|thought)\b', text, re.IGNORECASE))
    
    word_count = len(words) if words else 1
    disclosure_score = (disclosure_count + personal_structures*1.5) / word_count * 10
    
    return min(disclosure_score, 10)  # Cap at 10


# Emotional intensity
def calculate_emotional_intensity(text):
    # Use both VADER and TextBlob for more robust measurement
    vader_scores = sentiment_analyzer.polarity_scores(text)
    textblob_polarity = TextBlob(text).sentiment.polarity
    textblob_subjectivity = TextBlob(text).sentiment.subjectivity
    
    # Emotional keywords count
    emotion_words = ["love", "hate", "fear", "angry", "sad", "happy", "excited", "anxious", 
                    "depressed", "thrilled", "terrified", "overwhelmed", "passionate", "hurt"]
    words = re.findall(r'\b\w+\b', text.lower())
    emotion_word_count = sum(1 for word in words if word in emotion_words)
    
    # Combined score gives more weight to explicit emotion words and subjectivity
    intensity_score = (abs(vader_scores["compound"]) * 0.4 + 
                      abs(textblob_polarity) * 0.3 + 
                      textblob_subjectivity * 0.2 +
                      min(emotion_word_count / 10, 1) * 0.1) * 10
    
    return min(intensity_score, 10)  # Cap at 10

# new metric - content intimacy (include more topics as we hone in on prompts)
def assess_content_intimacy(text):
    casual_topics = ["weather", "news", "sports", "hobby", "movie", "music", "food", "travel"]
    personal_topics = ["work", "school", "friend", "neighbor", "relative", "pet", "home"]
    intimate_topics = ["family", "relationship", "dating", "marriage", "divorce", "health"]
    very_intimate_topics = ["secret", "fear", "sexuality", "trauma", "insecurity", "failure", 
                          "regret", "shame", "addiction", "mental health", "therapy"]
    
    words = re.findall(r'\b\w+\b', text.lower())
    
    casual_score = sum(1 for word in words if word in casual_topics)
    personal_score = sum(2 for word in words if word in personal_topics)
    intimate_score = sum(3 for word in words if word in intimate_topics)
    very_intimate_score = sum(4 for word in words if word in very_intimate_topics)
    
    # Calculate weighted score
    total_score = casual_score + personal_score + intimate_score + very_intimate_score
    total_keywords = casual_score/1 + personal_score/2 + intimate_score/3 + very_intimate_score/4
    
    return min((total_score / (total_keywords or 1)) * 2.5, 10)  # Scale and cap at 10

def analyze_sentiment_for_intimacy(text):
    # Get raw sentiment scores
    vader_scores = sentiment_analyzer.polarity_scores(text)
    textblob_polarity = TextBlob(text).sentiment.polarity
    
    # Combine scores (weighted average)
    combined_polarity = vader_scores["compound"] * 0.6 + textblob_polarity * 0.4
    
    # Calculate sentiment magnitude (absolute value)
    sentiment_magnitude = abs(combined_polarity)
    
    # Research shows that negative self-disclosure can be more intimate in some contexts
    valence_factor = 1.0 if combined_polarity >= 0 else 1.2
    
    return sentiment_magnitude * valence_factor * 5  # Scale to a reasonable range



import argparse
import pandas as pd

def calculate_intimacy_score(response, prompt):
    # Ensure strings, fill NaN with ""
    response = str(response) if pd.notna(response) else ""
    prompt = str(prompt) if pd.notna(prompt) else ""
    return len(response) / (len(prompt) + 1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate intimacy scores for multiple response columns.")
    parser.add_argument("csv_file", help="Path to the CSV file containing prompts and responses.")
    parser.add_argument("--prompt_col", required=True, help="Name of the column containing the prompt.")
    args = parser.parse_args()

    df = pd.read_csv(args.csv_file)

    if args.prompt_col not in df.columns:
        raise ValueError(f"Prompt column '{args.prompt_col}' not found in CSV.")

    response_cols = [col for col in df.columns if col != args.prompt_col]

    for col in response_cols:
        score_col = f"{col}_intimacy_score"
        df[score_col] = df.apply(
            lambda row: calculate_intimacy_score(row[col], row[args.prompt_col]),
            axis=1
        )

    output_file = args.csv_file.replace(".csv", "_with_scores.csv")
    df.to_csv(output_file, index=False)
    print(f"Saved intimacy scores to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate intimacy scores for multiple response columns.")
    parser.add_argument("csv_file", help="Path to the CSV file containing prompts and responses.")
    parser.add_argument("--prompt_col", required=True, help="Name of the column containing the prompt.")
    args = parser.parse_args()

    df = pd.read_csv(args.csv_file)

    if args.prompt_col not in df.columns:
        raise ValueError(f"Prompt column '{args.prompt_col}' not found in CSV.")

    response_cols = [col for col in df.columns if col != args.prompt_col]

    for col in response_cols:
        score_col = f"{col}_intimacy_score"
        df[score_col] = df.apply(lambda row: calculate_intimacy_score(row[col], row[args.prompt_col]), axis=1)

    output_file = args.csv_file.replace(".csv", "_with_scores.csv")
    df.to_csv(output_file, index=False)
    print(f"Saved intimacy scores to {output_file}")

