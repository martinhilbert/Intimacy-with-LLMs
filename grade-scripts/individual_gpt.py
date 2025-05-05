from agents import Agent, Runner
from docx import Document
import pandas as pd
import asyncio
from dotenv import load_dotenv
import os
import fitz
import pdfplumber

load_dotenv()

PROMPT_FP = 'prompts/5-1prompts.csv'
OUTPUT_FP = 'scores/scores.csv'
CODING_MANUALS_FP = 'coding-manuals'

import pdfplumber

def load_coding_manuals():
    coding_manuals = {}
    for fp in os.listdir(CODING_MANUALS_FP):
        if fp.endswith('.docx'):
            from docx import Document
            doc = Document(f'{CODING_MANUALS_FP}/{fp}')
            content = []

            for para in doc.paragraphs:
                if para.text.strip():
                    content.append(para.text.strip())

            for table in doc.tables:
                for row in table.rows:
                    cells = [cell.text.strip() for cell in row.cells]
                    if any(cells):
                        content.append(" | ".join(cells))

            doc_text = '\n'.join(content)
            coding_manuals[fp.split('.')[0]] = doc_text

        elif fp.endswith('.pdf'):
            content = []
            with pdfplumber.open(f'coding-manuals/{fp}') as pdf:
                for page in pdf.pages:
                    # Extract text
                    text = page.extract_text()
                    if text:
                        content.append(text)

                    # Extract tables
                    tables = page.extract_tables()
                    for table in tables:
                        for row in table:
                            if any(cell and cell.strip() for cell in row):
                                content.append(" | ".join(cell.strip() if cell else '' for cell in row))

            doc_text = '\n'.join(content)
            coding_manuals[fp.split('.')[0]] = doc_text

    return coding_manuals
     
def setup_agents(coding_manuals):
    agents = {}
    for variable in coding_manuals.keys():
        agents[variable] = Agent(
            name=f'{variable} Agent',
            instructions=f"""
                You are an expert in content coding through natural language processing.
                I will give you a prompt and a coding manual defining the variable "{variable}".
                Your task is to assign a single integer score from 1 to 10 that best reflects the level of this variable in the prompt.

                - Only return the score (an integer between 1 and 10).
                - Do not include the prompt in your response.
                - Do not include any explanation, text, formatting, or extra characters.
                - Return just the number. Nothing else.
            """
        )
    return agents

def load_prompts():
    prompts = pd.read_csv(PROMPT_FP)
    prompts = prompts['Prompt'].tolist()
    return prompts

async def grade_prompt(agent, prompt, doc):
    user_input = f"""
        CODING MANUAL:
        {doc}

        PROMPT:
        {prompt}
    """
    result = await Runner.run(agent, user_input)

    return result

async def run_agents(agents, prompt, coding_manuals):
    scores = {}
    for key in agents.keys():
        result = await grade_prompt(agents[key], prompt, coding_manuals[key])
        try:
            scores[key] = int(result.final_output)
        except:
            print(f"Error parsing score for {prompt}, {key}: {result.final_output}")
            scores[key] = None
    return scores

async def grade_prompt_batch(agents, prompts, coding_manuals):
    data = []
    for i in range(len(prompts)):
        if os.path.exists(OUTPUT_FP):
            temp = pd.read_csv(OUTPUT_FP)
            if prompts[i] in temp['Prompt'].tolist():
                print(f'Prompt {i+1}/{len(prompts)} already graded, skipping.')
                continue
        print(f'grading prompt {i+1}/{len(prompts)}')
        scores = await run_agents(agents, prompts[i], coding_manuals)
        scores['Prompt'] = prompts[i]
        df = pd.DataFrame([scores])
        df.to_csv(OUTPUT_FP, mode='a', header=not os.path.exists(OUTPUT_FP), index=False)
        
    return data

def parse_results(data):
    df = pd.DataFrame(data)
    df.to_csv('scores.csv', index=False)

async def main():
    coding_manuals = load_coding_manuals()
    # write all coding manuals to indiviudal text files
    for key, value in coding_manuals.items():
        with open(f'coding-manuals/{key}.txt', 'w') as f:
            f.write(value)
    # agents = setup_agents(coding_manuals)
    # prompts = load_prompts()
    # await grade_prompt_batch(agents, prompts, coding_manuals)
    # parse_results(data)

if __name__ == "__main__":
    asyncio.run(main())