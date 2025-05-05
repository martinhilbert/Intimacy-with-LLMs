from agents import Agent, Runner
from docx import Document
import pandas as pd
import asyncio
from google import genai
from dotenv import load_dotenv
import os
import anthropic
import fitz

load_dotenv()

PROMPT_FP = 'prompts/5-1prompts.csv'
OUTPUT_FP = 'scores/scores_claude.csv'
MODEL_ID = 'claude-3-7-sonnet-20250219'
CODING_MANUALS_FP = 'coding-manuals'

client = anthropic.Anthropic()  

def load_coding_manuals():
    coding_manuals = {}
    for fp in os.listdir(CODING_MANUALS_FP):
        full_path = os.path.join(CODING_MANUALS_FP, fp)

        if fp.endswith('.docx'):
            doc = Document(f'{CODING_MANUALS_FP}/{fp}')
            content = []

            # get paragarph text
            for para in doc.paragraphs:
                if para.text.strip():
                    content.append(para.text.strip())

            # get scoring table
            for table in doc.tables:
                for row in table.rows:
                    cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if cells:
                        content.append(" | ".join(cells))

            doc = '\n'.join(content)
            coding_manuals[fp.split('.')[0]] = doc
        elif fp.endswith('.pdf'):
            with fitz.open(full_path) as pdf:
                text = ''
                for page in pdf:
                    text += page.get_text()
            coding_manuals[fp.split('.')[0]] = text.strip()
    return coding_manuals

def run_agent(prompt, variable, coding_manual):
    system_instr = f"""
        You are an expert in content coding through natural language processing.
        I will give you a prompt and a coding manual defining the variable "{variable}".
        Your task is to assign a single integer score from 1 to 10 that best reflects the level of this variable in the prompt.

        - Only return the score (an integer between 1 and 10).
        - Do not include the prompt in your response.
        - Do not include any explanation, text, formatting, or extra characters.
        - Return just the number. Nothing else.
    """

    contents = f"""
    CODING MANUAL:
    {coding_manual}

    PROMPT:
    {prompt}
     """
    
    response = client.messages.create(
        model=MODEL_ID,
        max_tokens=100,
        messages=[
            {"role": "user", "content": contents}
        ],
        system=system_instr,
    )

    print(response)

    return response

def load_prompts():
    prompts = pd.read_csv(PROMPT_FP)
    prompts = prompts['Prompt'].tolist()
    return prompts

def run_agents(prompt, coding_manuals):
    scores = {}
    for key in coding_manuals.keys():
        response = run_agent(prompt, key, coding_manuals[key])
        try:
            scores[key] = int(float(response.content[0].text.strip()))
        except Exception as e:
            scores[key] = -1 # do this for now
    
    return scores

async def grade_prompt_batch(prompts, coding_manuals):
    data = []
    for i in range(len(prompts)):
        if os.path.exists(OUTPUT_FP):
            temp = pd.read_csv(OUTPUT_FP)
            if prompts[i] in temp['Prompt'].tolist():
                print(f'Prompt {i+1}/{len(prompts)} already graded, skipping.')
                continue
        print(f'grading prompt {i+1}/{len(prompts)}')
        prompt = prompts[i]
        scores = run_agents(prompt, coding_manuals)
        scores['Prompt'] = prompts[i]
        df = pd.DataFrame([scores])
        df.to_csv(OUTPUT_FP, mode='a', header=not os.path.exists(OUTPUT_FP), index=False)
        
    return data

async def main():
    coding_manuals = load_coding_manuals()
    print(coding_manuals.keys())
    for manual in coding_manuals.keys():
        # write manual to txt file
        with open(f'{manual}.txt', 'w') as f:
            f.write(coding_manuals[manual])
    # prompts = load_prompts()
    # await grade_prompt_batch(prompts, coding_manuals)

if __name__ == "__main__":
    asyncio.run(main())