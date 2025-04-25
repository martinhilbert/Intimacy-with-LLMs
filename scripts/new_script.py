import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.special import expit  # Sigmoid function
import os

# Load pre-trained model and tokenizer
MODEL_NAME = "roberta-base"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

def calculate_intimacy(text):
    """
    Calculate intimacy score using RoBERTa-based model architecture.
    """
    inputs = tokenizer(str(text)[:512], return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    scores = expit(outputs.logits.numpy()[0])
    return float(scores[1] - scores[0])

def process_csv(input_file):
    """
    Apply intimacy score to all text columns in a CSV file.
    """
    df = pd.read_csv(input_file)
    new_df = pd.DataFrame()

    for column in df.columns:
        new_col_name = f"{column}_intimacy_score"
        new_df[new_col_name] = df[column].astype(str).apply(calculate_intimacy)

    # Compose output filename
    base, ext = os.path.splitext(input_file)
    output_file = f"{base}_graded.csv"
    new_df.to_csv(output_file, index=False)
    print(f"Processed {len(df)} rows. Output saved to {output_file}")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Measure intimacy in all columns of a text CSV file')
    parser.add_argument('--input', required=True, help='Input CSV file')

    args = parser.parse_args()
    process_csv(args.input)
