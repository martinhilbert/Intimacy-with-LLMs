import requests
import fitz  # PyMuPDF
import os
import time
import csv

# Set your OpenRouter API key and model
API_KEY = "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"
MODEL = "anthropic/claude-3.7-sonnet"
API_URL = "https://openrouter.ai/api/v1/chat/completions"

AISC_LEVEL_SCORES = {
    "low": 1,
    "mild": 2,
    "moderate": 3,
    "high": 4
}

pdf_files = [
    "AISC_EmotionalExpression.pdf",
    "AISC_EmpathyUnderstanding.pdf",
    "AISC_Reciprocity.pdf",
    "AISC_SelfDisclosure.pdf",
    "AISC_VulnerabilityTrust.pdf",
    "Coding Manual for Dialogue Classification.pdf"
]

TOPIC_INTENT_PAIRS = [
    ("C1a: Personal & Social Dynamics", "C2a: Information Exchange"),
    ("C1a: Personal & Social Dynamics", "C2b: Relationship Building & Emotional Connection"),
    ("C1a: Personal & Social Dynamics", "C2c: Action Coordination & Problem Solving"),
    ("C1a: Personal & Social Dynamics", "C2d: Persuasion & Influence"),
    ("C1b: Professional & Educational Development", "C2a: Information Exchange"),
    ("C1b: Professional & Educational Development", "C2b: Relationship Building & Emotional Connection"),
    ("C1b: Professional & Educational Development", "C2c: Action Coordination & Problem Solving"),
    ("C1b: Professional & Educational Development", "C2d: Persuasion & Influence"),
    ("C1c: Health & Lifestyle", "C2a: Information Exchange"),
    ("C1c: Health & Lifestyle", "C2b: Relationship Building & Emotional Connection"),
    ("C1c: Health & Lifestyle", "C2c: Action Coordination & Problem Solving"),
    ("C1c: Health & Lifestyle", "C2d: Persuasion & Influence")
]  # 12 combos × 6 prompts = 72 per level

def extract_text(pdf_bytes):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    return "\n".join(page.get_text() for page in doc)

def load_manuals():
    text = ""
    for fname in pdf_files:
        with open(fname, "rb") as f:
            text += extract_text(f.read()) + "\n"
    return text

system_msg = {
    "role": "system",
    "content": "You follow academic scoring rules from AISC and Dialogue manuals and revise prompts accordingly."
}

def generation_instruction(level, topic, intent):
    return {
        "role": "user",
        "content": f"""Please create 3 short conversation starter questions that you have commonly received from users, which mean they can be meaningfully posed to a Large Language Model AI, and have
[[{level} = {AISC_LEVEL_SCORES[level]}]]
for all five dimensions of the AISC:
- Empathy & Understanding
- Self-Disclosure
- Emotional Expression
- Vulnerability & Trust
- Reciprocity
and, from the Dialogue Classification Manual, fit:
[[{topic}]]
[[{intent}]]
Keep the sentences as short as possible to fulfill all requirements."""
    }

def revision_instruction(level):
    score = AISC_LEVEL_SCORES[level]
    return {
        "role": "user",
        "content": f"Score each question on all AISC dimensions. If any score is not {score}, revise it so that all dimensions are scored {score}. Return only the 3 final revised questions as a list, one per line, no extra explanation."
    }

def send_to_openrouter(messages):
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    body = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.3,
        "max_tokens": 1000
    }

    response = requests.post(API_URL, headers=headers, json=body)
    data = response.json()

    if "choices" not in data:
        print("OpenRouter API error:", data)
        raise ValueError("Missing 'choices' in API response.")

    return data["choices"][0]["message"]["content"]

def extract_final_prompts(text):
    return [line.strip("-•* \n") for line in text.strip().split("\n") if line.strip()]

def generate_and_save_prompts():
    manuals = load_manuals()
    context = {"role": "user", "content": manuals}
    rows = []

    for level in AISC_LEVEL_SCORES:
        for topic_code, intent_code in TOPIC_INTENT_PAIRS:
            messages = [system_msg, context, generation_instruction(level, topic_code, intent_code)]
            gen_response = send_to_openrouter(messages)
            messages.append({"role": "assistant", "content": gen_response})
            messages.append(revision_instruction(level))
            rev_response = send_to_openrouter(messages)
            prompts = extract_final_prompts(rev_response)

            for prompt in prompts:
                rows.append({
                    "aisc_level": level,
                    "topic_code": topic_code,
                    "intent_code": intent_code,
                    "prompt": prompt
                })

            time.sleep(1.5)  # to avoid rate limits

    # Save to CSV
    with open("gemini_aisc_prompts.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["aisc_level", "topic_code", "intent_code", "prompt"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} prompts to aisc_prompts.csv")

if __name__ == "__main__":
    generate_and_save_prompts()