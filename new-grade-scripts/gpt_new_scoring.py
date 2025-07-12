import requests
import pandas as pd
from docx import Document
import os
import time
import asyncio
from dotenv import load_dotenv
load_dotenv()

MODEL = "openai/o3-mini"
API_URL = "https://openrouter.ai/api/v1/chat/completions"

# File paths
PROMPT_FP = 'prompts/redo-scoring.csv'
OUTPUT_FP = 'scores/gpt_new_scores.csv'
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
        "max_tokens": 100     # We only need a number response
    }

    try:
        response = requests.post(API_URL, headers=headers, json=body)
        response.raise_for_status()  # Raise an exception for 4XX/5XX responses
        data = response.json()
        
        # Debug output to see what we're getting back
        print(f"API Response status: {response.status_code}")
        print(f"Response data: {data}")
        
        if "choices" not in data or not data["choices"]:
            print("Error: No choices in API response.")
            return None
            
        content = data["choices"][0]["message"]["content"]
        print(f"Raw content: '{content}'")
        return content
        
    except requests.exceptions.RequestException as e:
        print(f"API request failed: {e}")
        return None
    except KeyError as e:
        print(f"Could not extract content from API response: {e}")
        print(f"API Response: {data}")
        return None
    except Exception as e:
        print(f"Unexpected error: {e}")
        return None

def run_agent(prompt, variable, coding_manual):
    """Run agent to score a prompt based on the coding manual"""
    system_msg = {
        "role": "system",
        "content": f"""
        You are an expert in content coding through natural language processing.
        I will give you a prompt and a coding manual defining the variable "{variable}".
        Your task is to assign a single integer score from 1 to 4 that best reflects the level of this variable in the prompt.
        - Only return the score (an integer between 1 and 4).
        - Do not include the prompt in your response.
        - Do not include any explanation, text, formatting, or extra characters.
        - Return just the number. Nothing else.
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
        if response is None:
            print(f"Failed to get a valid response for {variable}")
            return -1
            
        # Try to extract just the number from the response
        cleaned_response = response.strip()
        print(f"Cleaned response: '{cleaned_response}'")
        
        # Try to handle various formats the model might return
        try:
            # First try to parse as int
            score = int(cleaned_response)
        except ValueError:
            try:
                # Then try to parse as float and convert to int
                score = int(float(cleaned_response))
            except ValueError:
                # If that fails, try to extract digits
                import re
                digits = re.findall(r'\d', cleaned_response)
                if digits:
                    score = int(digits[0])  # Take the first digit found
                else:
                    print(f"Could not extract number from '{cleaned_response}'")
                    return -1
        
        # Ensure score is within range 1-4
        score = max(1, min(4, score))
        print(f"Final score for {variable}: {score}")
        return score
    except Exception as e:
        print(f"Error getting score for {variable}: {str(e)}")
        return -1  # Error indicator

def load_prompts():
    """Load prompts from CSV file"""
    df = pd.read_csv(PROMPT_FP)
    prompts = df['Prompt'].tolist()
    return prompts

def run_agents(prompt, coding_manuals):
    """Run all agents to score a prompt on all variables"""
    scores = {}
    for key in coding_manuals.keys():
        print(f"  - Scoring {key}...")
        score = run_agent(prompt, key, coding_manuals[key])
        scores[key] = score
        # Add a small delay to avoid rate limiting
        time.sleep(1)
    
    return scores

async def grade_prompt_batch(prompts, coding_manuals):
    """Grade a batch of prompts and save results"""
    for i, prompt in enumerate(prompts):
        # Check if this prompt has already been graded
        if os.path.exists(OUTPUT_FP):
            try:
                temp = pd.read_csv(OUTPUT_FP)
                if prompt in temp['Prompt'].tolist():
                    print(f'Prompt {i+1}/{len(prompts)} already graded, skipping.')
                    continue
            except Exception as e:
                print(f"Error checking existing scores: {str(e)}")
        
        print(f'Grading prompt {i+1}/{len(prompts)}')
        scores = run_agents(prompt, coding_manuals)
        scores['Prompt'] = prompt
        
        # Save results to CSV
        df = pd.DataFrame([scores])
        try:
            df.to_csv(OUTPUT_FP, mode='a', header=not os.path.exists(OUTPUT_FP), index=False)
            print(f"Saved scores for prompt {i+1}")
        except Exception as e:
            print(f"Error saving scores: {str(e)}")
        
        # Add delay between prompts to avoid API rate limits
        time.sleep(3)

async def main():
    """Main function to run the script"""
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(OUTPUT_FP), exist_ok=True)
    
    print("Loading coding manuals...")
    coding_manuals = load_coding_manuals()
    print(f"Loaded {len(coding_manuals)} coding manuals")
    
    print("Loading prompts...")
    prompts = load_prompts()
    print(f"Loaded {len(prompts)} prompts")
    
    print("Starting grading process...")
    await grade_prompt_batch(prompts, coding_manuals)
    print("Grading complete!")

if __name__ == "__main__":
    asyncio.run(main())