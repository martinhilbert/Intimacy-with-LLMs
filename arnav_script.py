#!/usr/bin/env python3
import spacy
import re
import json
import argparse
from collections import Counter
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Create a global sentiment analyzer instance (for efficiency)
sentiment_analyzer = SentimentIntensityAnalyzer()

def count_hedging_frequency(text):
    """
    Count occurrences of hedging terms in the text.
    Returns a tuple: (hedge_counts dictionary, total number of hedges).
    """
    # Hedging term lists (sourced from several research papers)
    modal_auxiliary_verbs = ["may", "might", "can", "could", "would", "should"]
    modal_lexical_verbs = [
        "seem", "appear", "believe", "assume", "suggest", "estimate",
        "tend", "think", "argue", "indicate", "propose", "speculate"
    ]
    adjectival_adverbial_phrases = [
        "possible", "probable", "unlikely", "presumably", "apparently",
        "perhaps", "possibly", "probably", "virtually"
    ]
    introductory_phrases = [
        "i believe", "we think", "to our knowledge", "it is our view that", "we feel that"
    ]
    conditional_clauses = ["if true", "if anything"]
    approximators = [
        "approximately", "roughly", "about", "often", "occasionally",
        "generally", "usually", "somewhat", "somehow"
    ]
    compound_hedges = ["it may appear", "it seems likely that", "it would indicate that", "this probably indicates"]

    # Combine all hedging terms into one list
    hedging_terms = (
        modal_auxiliary_verbs + modal_lexical_verbs +
        adjectival_adverbial_phrases + introductory_phrases +
        conditional_clauses + approximators + compound_hedges
    )

    # Tokenize text (using simple regex)
    words = re.findall(r'\b\w+\b', text.lower())

    # Count occurrences of hedging terms
    hedge_counts = Counter(word for word in words if word in hedging_terms)
    total_hedges = sum(hedge_counts.values())

    return hedge_counts, total_hedges


def get_normalized_hedging_frequency(text):
    """
    Calculate normalized hedging frequency for a single text.
    Returns the ratio of hedge words to total words.
    """
    total_words = len(re.findall(r'\b\w+\b', text))
    _, total_hedges = count_hedging_frequency(text)
    return total_hedges / total_words if total_words > 0 else 0


def get_pronoun_usage(text):
    """
    Calculate the ratio of personal pronouns to total words in the text.
    """
    personal_pronouns = [
        "i", "me", "my", "mine", "myself",
        "you", "your", "youre", "yours", "yourself", "yourselves",
        "he", "him", "his", "himself",
        "she", "her", "hers", "herself",
        "it", "its", "itself",
        "we", "us", "our", "ours", "ourselves",
        "they", "them", "their", "theirs", "themselves"
    ]

    text_lower = text.lower()
    # Remove punctuation to simplify matching
    text_clean = re.sub(r'[^\w\s]', '', text_lower)
    tokens = text_clean.split()
    num_words = len(tokens)
    num_pronouns = sum(1 for token in tokens if token in personal_pronouns)

    return num_pronouns / num_words if num_words > 0 else 0


def calculate_emotional_intensity(text):
    """
    Calculate emotional intensity using VADER sentiment analysis.
    Returns a dictionary with 'emotion_strength' and 'emotion_polarity'.
    """
    scores = sentiment_analyzer.polarity_scores(text)
    return {"emotion_strength": abs(scores["compound"]), "emotion_polarity": scores["compound"]}


def calculate_lexical_complexity(text):
    """
    Calculate lexical complexity using a formula based on average sentence length
    and the percentage of complex words (defined here as words with at least 3 vowels).
    """
    words = re.findall(r'\w+', text)
    # Split the text into sentences based on common sentence-ending punctuation.
    sentences = [s for s in re.split(r'[.!?]', text) if s.strip()]
    if not sentences:
        sentences = [text]  # Fall back: treat the whole text as one sentence.

    # Define a word as 'complex' if it has 3 or more vowels (including 'y').
    complex_words = [word for word in words if len(re.findall(r'[aeiouy]', word.lower())) >= 3]

    avg_sentence_length = len(words) / len(sentences) if sentences else 0
    percent_complex_words = (len(complex_words) / len(words) * 100) if words else 0

    # A simple formula that weighs sentence length and complex word percentage.
    return 0.4 * (avg_sentence_length + percent_complex_words)


def get_metrics(text):
    """
    Compute and return all metrics for a single text as a flat dictionary.
    Removed hedge counts and total hedges, and flattened emotional intensity.
    """
    normalized_hedge = get_normalized_hedging_frequency(text)
    pronoun_ratio = get_pronoun_usage(text)
    emotional_intensity = calculate_emotional_intensity(text)
    lexical_complexity = calculate_lexical_complexity(text)

    return {
        "normalized_hedging_frequency": normalized_hedge,
        "pronoun_usage": pronoun_ratio,
        "emotion_strength": emotional_intensity["emotion_strength"],
        "emotion_polarity": emotional_intensity["emotion_polarity"],
        "lexical_complexity": lexical_complexity
    }


def main():
    parser = argparse.ArgumentParser(
        description="Calculate textual metrics from responses."
    )
    parser.add_argument(
        "input_file",
        help=("Path to input file containing responses. "
              "Optimal format is a JSON array of strings. "
              "Alternatively, a newline-separated text file.")
    )
    parser.add_argument(
        "output_file",
        nargs="?",
        help=("Path to output file where results will be saved in JSON format. "
              "If not provided, results will be printed to stdout.")
    )
    parser.add_argument(
        "--metrics-only",
        action="store_true",
        help="Output only the computed metrics (omit the original text)."
    )
    args = parser.parse_args()

    # Read the input file.
    with open(args.input_file, "r", encoding="utf-8") as f:
        try:
            data = json.load(f)
            # Expecting a JSON array of strings.
            if isinstance(data, list) and all(isinstance(item, str) for item in data):
                texts = data
            else:
                raise ValueError("JSON content is not a list of strings.")
        except (json.JSONDecodeError, ValueError):
            # Fallback: treat each non-empty line as a separate response.
            f.seek(0)
            texts = [line.strip() for line in f if line.strip()]

    # Compute metrics for each text.
    results = []
    for text in texts:
        metrics = get_metrics(text)
        if args.metrics_only:
            results.append(metrics)
        else:
            # Merge the text and metrics into one flat dictionary.
            entry = {"text": text}
            entry.update(metrics)
            results.append(entry)

    output_json = json.dumps(results, indent=2)

    # Write output to the specified file or print to stdout.
    if args.output_file:
        with open(args.output_file, "w", encoding="utf-8") as out_file:
            out_file.write(output_json)
    else:
        print(output_json)


if __name__ == "__main__":
    main()
