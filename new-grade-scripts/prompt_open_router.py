import pandas as pd
import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_URL = "https://openrouter.ai/api/v1/chat/completions"
TEMPERATURE = 0.3

MODEL = 'anthropic/claude-sonnet-4' # e.g. 'google/gemini-2.5-flash-preview'
PROMPT_FP = 'final_stimuli.csv' # e.g. 'prompts.csv'
OUTPUT_FP = 'gen_responses/anthropic-claude-sonnet-4-responses.csv' # e.g. 'gemini-2.5-flash-preview-responses'

def ensure_output_file():
    if not os.path.exists(OUTPUT_FP):
        df = pd.DataFrame(columns=["Prompt", "Response"])
        df.to_csv(OUTPUT_FP, index=False)

def load_prompts():
    df = pd.read_csv(PROMPT_FP)
    return df['Prompt'].tolist()

def send_to_openrouter(messages):
    """Send messages to OpenRouter API and get response"""
    headers = {
        "Authorization": f"Bearer {os.getenv('OPENROUTER_API_KEY')}",
        "Content-Type": "application/json"
    }
    body = {
        "model": MODEL,
        "messages": messages,
        "temperature": TEMPERATURE
    }

    response = requests.post(API_URL, headers=headers, json=body)
    data = response.json()

    if "choices" not in data:
        print("OpenRouter API error:", data)
        raise ValueError("Missing 'choices' in API response.")

    return data["choices"][0]["message"]["content"]

def generate_responses(prompts):
    for (i, prompt) in enumerate(prompts):
        prompt = prompt.strip()
        print(f"Processing prompt {i+1}/{len(prompts)}: {prompt}")
        try:
            temp = pd.read_csv(OUTPUT_FP)
            existing_prompts = temp['Prompt'].astype(str).str.strip().tolist()
            if prompt in existing_prompts:
                print(f"Skipping already processed prompt: {prompt}")
                continue

            messages = [{"role": "user", "content": prompt}]
            response = send_to_openrouter(messages)

            row = pd.DataFrame([{"Prompt": prompt, "Response": response}])
            row.to_csv(OUTPUT_FP, mode='a', index=False, header=False)

        except Exception as e:
            print(f"Error processing prompt '{prompt}': {str(e)}")
    """
    results = []
    for (i, prompt) in enumerate(prompts):
        messages = [{"role": "user", "content": prompt}]
        print(f"Processing prompt {i+1}/{len(prompts)}: {prompt}")
        try:
            temp = pd.read_csv(OUTPUT_FP)
            if prompt in temp['Prompt'].values:
                print(f"Skipping already processed prompt: {prompt}")
                continue
            response = send_to_openrouter(messages)
            #results.append({"Prompt": prompt, "Response": response})
            #pd.DataFrame(results).to_csv(OUTPUT_FP, index=False, mode='a', header=not os.path.exists(OUTPUT_FP))
            row = pd.DataFrame([{"Prompt": prompt, "Response": response}])
            row.to_csv(OUTPUT_FP, mode='a', index=False, header=False)

            print(f"Error processing prompt '{prompt}': {str(e)}")
            results.append({"Prompt": prompt, "Response": None})
    return results
    """

def main():
    ensure_output_file()
    prompts = load_prompts()
    generate_responses(prompts)
    

if __name__ == "__main__":
    main()

