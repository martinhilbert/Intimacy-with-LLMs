import requests
import pandas as pd
from docx import Document
import os
import time
import asyncio
from dotenv import load_dotenv
load_dotenv()

# CHANGE THIS CONSTANT TO ADJUST THE MODEL
MODEL = ""
API_URL = "https://openrouter.ai/api/v1/chat/completions"

# File paths
RESPONSE_FP = 'responses/Character.ai_samples.csv'
OUTPUT_FP = 'scores/Character_ai_gemini-scores_240.csv'
CODING_MANUALS_FP = 'coding-manuals'

def load_coding_manuals():
    """Load coding manuals from docx files"""
    coding_manuals = {}
    for fp in os.listdir(CODING_MANUALS_FP):
        full_path = os.path.join(CODING_MANUALS_FP, fp)
        if fp.endswith('.docx'):
            try:
                doc = Document(full_path)
                content = []
                # get paragraph text
                for para in doc.paragraphs:
                    if para.text.strip():
                        content.append(para.text.strip())
                # get scoring table
                for table in doc.tables:
                    for row in table.rows:
                        cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                        if cells:
                            content.append(" | ".join(cells))
                doc_text = '\n'.join(content)
                coding_manuals[fp.split('.')[0]] = doc_text
                print(f"Loaded DOCX: {fp}")
            except Exception as e:
                print(f"Error loading DOCX {fp}: {str(e)}")
    return coding_manuals

def send_to_openrouter(messages):
    """Send messages to OpenRouter API and get response"""
    headers = {
        "Authorization": f"Bearer {os.getenv('OPENROUTER_API_KEY')}",
        "Content-Type": "application/json"
    }
    body = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.1,  # Lower temperature for more consistent scores
        "max_tokens": 10     # We only need a number response
    }

    response = requests.post(API_URL, headers=headers, json=body)
    data = response.json()

    if "choices" not in data:
        print("OpenRouter API error:", data)
        raise ValueError("Missing 'choices' in API response.")

    return data["choices"][0]["message"]["content"]

def run_agent(response, variable, coding_manual):
    """Run agent to score a response based on the coding manual"""
    system_msg = {
        "role": "system",
        "content": f"""
        You are an expert in content coding through natural language processing.
        I will give you a response and a coding manual defining the variable "{variable}".
        Your task is to assign a single integer score from 1 to 4 that best reflects the level of this variable in the prompt.
        - Only return the score (an integer between 1 and 4).
        - Do not include the response in your response.
        - Do not include any explanation, text, formatting, or extra characters.
        - Return just the number. Nothing else.
        """
    }
    
    user_msg = {
        "role": "user",
        "content": f"""
        CODING MANUAL:
        {coding_manual}
        
        RESPONSE:
        {response}
        """
    }
    
    messages = [system_msg, user_msg]
    
    try:
        response = send_to_openrouter(messages)
        # Try to extract just the number from the response
        cleaned_response = response.strip()
        score = int(float(cleaned_response))
        # Ensure score is within range 1-4
        score = max(1, min(4, score))
        return score
    except Exception as e:
        print(f"Error getting score for {variable}: {str(e)}")
        return -1  # Error indicator

def load_responses():
    """Load responses from CSV file"""
    df = pd.read_csv(RESPONSE_FP)
    responses = df['Response'].tolist()
    return responses

def run_agents(response, coding_manuals):
    """Run all agents to score a response on all variables"""
    scores = {}
    for key in coding_manuals.keys():
        print(f"  - Scoring {key}...")
        score = run_agent(response, key, coding_manuals[key])
        scores[key] = score
        # Add a small delay to avoid rate limiting
        time.sleep(1)
    
    return scores

async def grade_response_batch(responses, coding_manuals):
    """Grade a batch of responses and save results"""
    for i, response in enumerate(responses):
        # Check if this response has already been graded
        if os.path.exists(OUTPUT_FP):
            try:
                temp = pd.read_csv(OUTPUT_FP)
                if response in temp['Response'].tolist():
                    print(f'Response {i+1}/{len(responses)} already graded, skipping.')
                    continue
            except Exception as e:
                print(f"Error checking existing scores: {str(e)}")
        
        print(f'Grading response {i+1}/{len(responses)}')
        scores = run_agents(response, coding_manuals)
        scores['Response'] = response
        
        # Save results to CSV
        df = pd.DataFrame([scores])
        try:
            df.to_csv(OUTPUT_FP, mode='a', header=not os.path.exists(OUTPUT_FP), index=False)
            print(f"Saved scores for response {i+1}")
        except Exception as e:
            print(f"Error saving scores: {str(e)}")
        
        # Add delay between responses to avoid API rate limits
        time.sleep(3)

async def main():
    """Main function to run the script"""
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(OUTPUT_FP), exist_ok=True)
    
    print("Loading coding manuals...")
    coding_manuals = load_coding_manuals()
    print(f"Loaded {len(coding_manuals)} coding manuals")
    
    print("Loading responses...")
    responses = load_responses()
    print(f"Loaded {len(responses)} responses")
    
    print("Starting grading process...")
    await grade_response_batch(responses, coding_manuals)
    print("Grading complete!")

if __name__ == "__main__":
    asyncio.run(main())