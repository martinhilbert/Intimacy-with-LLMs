import subprocess
import pandas as pd
import os

# Constants
MODEL = 'llama3.1:70B'  # Change this to any Ollama-compatible model
PROMPT_FP = 'final_stimuli.csv'     # Path to CSV with a 'Prompt' column
OUTPUT_FP = f'gen_responses/{MODEL.replace("/", "-")}-responses.csv'  # Output file path

def load_prompts():
    df = pd.read_csv(PROMPT_FP)
    return df['Prompt'].tolist()

def run_ollama(model: str, prompt: str) -> str:
    """Run a prompt through the specified Ollama model."""
    try:
        result = subprocess.run(
            ["ollama", "run", model],
            input=prompt.encode('utf-8'),
            capture_output=True,
            check=True
        )
        return result.stdout.decode('utf-8').strip()
    except subprocess.CalledProcessError as e:
        return f"ERROR: {e.stderr.decode('utf-8').strip()}"

def main():
    prompts = load_prompts()
    results = []

    print(f"\n🧠 Running model: {MODEL}")
    for idx, prompt in enumerate(prompts):
        print(f"→ Prompt {idx + 1}/{len(prompts)}")
        response = run_ollama(MODEL, prompt)
        results.append({
            'Prompt': prompt,
            MODEL: response
        })

    os.makedirs(os.path.dirname(OUTPUT_FP), exist_ok=True)
    pd.DataFrame(results).to_csv(OUTPUT_FP, index=False)
    print(f"\n Responses saved to: {OUTPUT_FP}")

if __name__ == "__main__":
    main()
