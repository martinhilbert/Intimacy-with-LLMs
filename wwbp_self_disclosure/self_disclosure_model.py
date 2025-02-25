import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Install required package (only needed once, can be commented out after installation)
# !pip install -q transformers

# Hugging Face access token
access_token = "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"

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained("wwbproj/empathic_conversations_self_disclosure", use_auth_token=access_token)
model = AutoModelForSequenceClassification.from_pretrained("wwbproj/empathic_conversations_self_disclosure", use_auth_token=access_token)
model.to('cuda:0')  # Move model to GPU if available

# Function to process a file and measure self-disclosure
def measure_self_disclosure(file_path, output_file):
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]
    
    results = []
    with open(output_file, 'w', encoding='utf-8') as out_f:
        for line in lines:
            inputs = tokenizer(line, return_tensors="pt").to('cuda:0')
            with torch.no_grad():
                score = model(**inputs).logits[0][0].item()
            results.append((line, score))
            out_f.write(f"{line}\t{score}\n")
    
    # Print results
    for statement, score in results:
        print(f"Statement: {statement}\nPredicted Self-Disclosure: {score}\n")

# Example usage
file_path = "responses.txt"  # Replace with the actual path to your text file
output_file = "self_disclosure_scores.txt"  # Output file to store results
measure_self_disclosure(file_path, output_file)
