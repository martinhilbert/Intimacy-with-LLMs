import pandas as pd
import os
from dotenv import load_dotenv
import anthropic

load_dotenv()

# Set up Anthropic client
client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

# Constants
MODEL = "claude-3-opus-20240229"
TEMPERATURE = 0.3
PROMPT_FP = "final_stimuli.csv"
OUTPUT_FP = "responses_from_stimuli/claude-3-opus-20240229-responses.csv"

def ensure_output_file():
    if not os.path.exists(OUTPUT_FP):
        df = pd.DataFrame(columns=["Prompt", "Response"])
        df.to_csv(OUTPUT_FP, index=False)

def load_prompts():
    df = pd.read_csv(PROMPT_FP)
    return df["Prompt"].tolist()

def send_to_anthropic(prompt):
    """Send prompt to Anthropic Claude and get response"""
    try:
        response = client.messages.create(
            model=MODEL,
            temperature=TEMPERATURE,
            max_tokens=1024,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        return response.content[0].text
    except Exception as e:
        print("Anthropic API error:", str(e))
        raise

def generate_responses(prompts):
    for i, prompt in enumerate(prompts):
        prompt = prompt.strip()
        print(f"Processing prompt {i+1}/{len(prompts)}: {prompt}")
        try:
            temp = pd.read_csv(OUTPUT_FP)
            existing_prompts = temp['Prompt'].astype(str).str.strip().tolist()
            if prompt in existing_prompts:
                print(f"Skipping already processed prompt: {prompt}")
                continue

            response = send_to_anthropic(prompt)

            row = pd.DataFrame([{"Prompt": prompt, "Response": response}])
            row.to_csv(OUTPUT_FP, mode='a', index=False, header=False)

        except Exception as e:
            print(f"Error processing prompt '{prompt}': {str(e)}")

def main():
    ensure_output_file()
    prompts = load_prompts()
    generate_responses(prompts)

if __name__ == "__main__":
    main()
