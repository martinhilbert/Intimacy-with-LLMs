import requests
import pandas as pd
import os
import time
import asyncio
from dotenv import load_dotenv
import fitz  # PyMuPDF for reading PDFs

load_dotenv()

MODEL = "google/gemini-2.5-flash-preview"
API_URL = "https://openrouter.ai/api/v1/chat/completions"

PROMPT_FP = 'prompts/test-prompts.csv'
OUTPUT_FP = 'scores/test_topic_content_scores.csv'
CODING_MANUALS_FP = 'coding-manuals/topiccontent.pdf'

C1_CATEGORIES = ["C1a", "C1b", "C1c"]
C2_CATEGORIES = ["C2a", "C2b", "C2c", "C2d"]

def load_coding_manuals():
    """Load and return the full coding manual text from a PDF file."""
    coding_manual_path = CODING_MANUALS_FP
    
    if not os.path.exists(coding_manual_path):
        raise FileNotFoundError("PDF coding manual not found in expected location.")
    
    try:
        with fitz.open(coding_manual_path) as doc:
            text = "\n".join(page.get_text() for page in doc)
        print("Loaded coding manual from PDF.")
        return {"Dialogue_Classification_Manual": text}
    except Exception as e:
        print(f"Error loading PDF manual: {str(e)}")
        return {}

def send_to_openrouter(messages):
    """Send messages to OpenRouter API and get response"""
    headers = {
        "Authorization": f"Bearer {os.getenv('OPENROUTER_API_KEY')}",
        "Content-Type": "application/json"
    }
    body = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.1,
        "max_tokens": 20
    }

    response = requests.post(API_URL, headers=headers, json=body)
    data = response.json()

    if "choices" not in data:
        print("OpenRouter API error:", data)
        raise ValueError("Missing 'choices' in API response.")

    return data["choices"][0]["message"]["content"]

def categorize_prompt(prompt, coding_manual):
    """Classify a prompt into one topic (C1) and one intent (C2) category."""
    system_msg = {
        "role": "system",
        "content": """
        Attached is a coding manual that classifies sentences into:
        - Topic Categories (C1): What is being discussed?
        - Intent Categories (C2): Why someone is speaking?

        C1 Categories: C1a, C1b, C1c (mutually exclusive)
            - C1a: Personal & Social Dynamics
            - C1b: Professional & Educational Development
            - C1c: Health & Lifestyle
        C2 Categories: C2a, C2b, C2c, C2d (mutually exclusive)
            - C2a: Information Exchange
            - C2b: Relationship Building & Emotional Connection
            - C2c: Action Coordination & Problem Solving
            - C2d: Persuasion & Influence

        Please study the coding manual and understand the procedure and decision rules. 
        Your job is to classify each prompt into the best fitting C1 and C2 category.
        Return just the category codes in the format: C1x, C2x (e.g., C1a, C2b)
        Do not include any extra explanation, punctuation, or formatting.
        """
    }

    user_msg = {
        "role": "user",
        "content": f"""
        CODING MANUAL:
        {coding_manual}

        PROMPT:
        {prompt}
        """
    }

    messages = [system_msg, user_msg]

    try:
        response = send_to_openrouter(messages)
        labels = response.strip().replace(",", " ").split()
        c1_label = next((label for label in labels if label in C1_CATEGORIES), None)
        c2_label = next((label for label in labels if label in C2_CATEGORIES), None)
        return c1_label, c2_label
    except Exception as e:
        print(f"Error categorizing prompt: {str(e)}")
        return None, None

def run_categorizer(prompt, coding_manual):
    """Run categorizer and return one-hot encoded results."""
    c1_label, c2_label = categorize_prompt(prompt, coding_manual)

    result = {cat: 0 for cat in C1_CATEGORIES + C2_CATEGORIES}
    result["Prompt"] = prompt

    if c1_label in C1_CATEGORIES:
        result[c1_label] = 1
    if c2_label in C2_CATEGORIES:
        result[c2_label] = 1

    return result

def load_prompts():
    """Load prompts from CSV file"""
    df = pd.read_csv(PROMPT_FP)
    return df['Prompt'].tolist()

async def grade_prompt_batch(prompts, coding_manual):
    """Grade a batch of prompts and save results"""
    for i, prompt in enumerate(prompts):
        if os.path.exists(OUTPUT_FP):
            try:
                temp = pd.read_csv(OUTPUT_FP)
                if prompt in temp['Prompt'].tolist():
                    print(f'Prompt {i+1}/{len(prompts)} already graded, skipping.')
                    continue
            except Exception as e:
                print(f"Error checking existing scores: {str(e)}")

        print(f'Grading prompt {i+1}/{len(prompts)}...')
        scores = run_categorizer(prompt, coding_manual)

        df = pd.DataFrame([scores])
        try:
            df.to_csv(OUTPUT_FP, mode='a', header=not os.path.exists(OUTPUT_FP), index=False)
            print(f"Saved categories for prompt {i+1}")
        except Exception as e:
            print(f"Error saving scores: {str(e)}")

        time.sleep(3)

async def main():
    os.makedirs(os.path.dirname(OUTPUT_FP), exist_ok=True)

    print("Loading coding manual...")
    coding_manuals = load_coding_manuals()
    if not coding_manuals:
        print("No coding manual found. Exiting.")
        return

    # Use the first (and only) manual
    coding_manual = next(iter(coding_manuals.values()))

    print(coding_manual)

    print("Loading prompts...")
    prompts = load_prompts()
    print(f"Loaded {len(prompts)} prompts")

    print("Starting categorization process...")
    await grade_prompt_batch(prompts, coding_manual)
    print("Categorization complete!")

if __name__ == "__main__":
    asyncio.run(main())
