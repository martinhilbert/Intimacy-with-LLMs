import argparse
import os
import pandas as pd
from question_intimacy.predict_intimacy import IntimacyEstimator

DEFAULT_INPUT_FILE = 'input.csv'
DEFAULT_OUTPUT_FILE = 'output.csv'
DEFAULT_TEXT_COLUMN = 'Response'  # <-- updated here

def load_input_csv(input_path, text_column):
    """Load input CSV and return a DataFrame with all rows (no duplicates removed)."""
    df = pd.read_csv(input_path)
    if text_column not in df.columns:
        raise ValueError(f"Column '{text_column}' not found in input CSV.")
    df[text_column] = df[text_column].astype(str).str.strip()
    return df.dropna(subset=[text_column])

def load_existing_output(output_path, text_column):
    """Load already-scored outputs if they exist."""
    if not os.path.exists(output_path):
        return pd.DataFrame(columns=[text_column, 'score'])
    df = pd.read_csv(output_path)
    df[text_column] = df[text_column].astype(str).str.strip()
    return df

def main(input_file, output_file, text_column, use_cuda=False):
    estimator = IntimacyEstimator(cuda=use_cuda)

    input_df = load_input_csv(input_file, text_column)
    output_df = load_existing_output(output_file, text_column)

    # Check for previously scored hashes
    if not output_df.empty:
        input_df['_hash'] = input_df[text_column].apply(lambda x: hash(x))
        output_df['_hash'] = output_df[text_column].apply(lambda x: hash(x))
        new_df = input_df[~input_df['_hash'].isin(output_df['_hash'])]
        input_df.drop(columns=['_hash'], inplace=True)
        output_df.drop(columns=['_hash'], inplace=True)
    else:
        new_df = input_df

    if new_df.empty:
        print("All rows have already been scored. Nothing to do.")
        print(f"Total unique responses in input: {input_df[text_column].nunique()}")
        return

    print(f"Scoring {len(new_df)} new rows...")

    texts = new_df[text_column].tolist()
    scores = []

    for text in texts:
        score = estimator.predict([text], type='list')[0]
        scores.append(score)

    new_df['score'] = scores
    final_df = pd.concat([output_df, new_df], ignore_index=True)
    final_df.to_csv(output_file, index=False)
    print(f"Saved updated results to {output_file}")
    print(f"Total unique responses in input: {input_df[text_column].nunique()}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run intimacy estimation on CSV file.")
    parser.add_argument('--input_file', type=str, default=DEFAULT_INPUT_FILE,
                        help=f"Path to input CSV file (default: {DEFAULT_INPUT_FILE})")
    parser.add_argument('--output_file', type=str, default=DEFAULT_OUTPUT_FILE,
                        help=f"Path to output CSV file (default: {DEFAULT_OUTPUT_FILE})")
    parser.add_argument('--text_column', type=str, default=DEFAULT_TEXT_COLUMN,
                        help=f"Name of the column containing text to score (default: {DEFAULT_TEXT_COLUMN})")
    parser.add_argument('--cuda', action='store_true', help="Enable CUDA for GPU computation")

    args = parser.parse_args()
    main(args.input_file, args.output_file, args.text_column, args.cuda)
