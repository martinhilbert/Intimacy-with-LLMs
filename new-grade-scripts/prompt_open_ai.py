import pandas as pd
import os
import openai
from dotenv import load_dotenv

load_dotenv()

# Create OpenAI client using the new SDK interface
client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Constants
MODEL = "gpt-4.5"
TEMPERATURE = 0.3
PROMPT_FP = "final_stimuli.csv"
OUTPUT_FP = "responses_from_stimuli/gpt-4.5-responses.csv"

def ensure_output_file():
    if not os.path.exists(OUTPUT_FP):
        df = pd.DataFrame(columns=["Prompt", "Response"])
        df.to_csv(OUTPUT_FP, index=False)

def load_prompts():
    df = pd.read_csv(PROMPT_FP)
    return df["Prompt"].tolist()

def send_to_openai(messages):
    """Send messages to OpenAI API and get response"""
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=TEMPERATURE
        )
        return response.choices[0].message.content
    except Exception as e:
        print("OpenAI API error:", str(e))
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

            messages = [{"role": "user", "content": prompt}]
            response = send_to_openai(messages)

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
