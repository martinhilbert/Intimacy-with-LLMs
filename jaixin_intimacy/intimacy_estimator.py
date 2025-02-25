from question_intimacy.predict_intimacy import IntimacyEstimator
import argparse

def read_file(file_path):
    """Reads a text file and returns a list of lines."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f.readlines() if line.strip()]

def write_results(output_path, texts, scores):
    """Writes the results to an output file."""
    with open(output_path, 'w', encoding='utf-8') as f:
        for text, score in zip(texts, scores):
            f.write(f"{text}\t{score}\n")

def main(input_file, output_file, use_cuda=False):
    """Runs intimacy estimation on a text file and saves results."""
    inti = IntimacyEstimator(cuda=use_cuda)
    texts = read_file(input_file)
    scores = inti.predict(texts, type='list')
    write_results(output_file, texts, scores)
    print(f"Results saved to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run intimacy estimation on a text file.")
    parser.add_argument("input_file", type=str, help="Path to the input text file.")
    parser.add_argument("output_file", type=str, help="Path to save the output results.")
    parser.add_argument("--cuda", action="store_true", help="Enable CUDA for GPU computation.")
    
    args = parser.parse_args()
    main(args.input_file, args.output_file, args.cuda)