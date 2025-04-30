from agents import Agent, Runner
from docx import Document
import pandas as pd
import io
import asyncio
from dotenv import load_dotenv
import os
import json

load_dotenv()

def load_coding_manuals():
    coding_manuals = {}
    for fp in os.listdir('coding-manuals'):
        doc = Document(f'coding-manuals/{fp}')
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


async def main():
    coding_manuals = load_coding_manuals()
    agents = setup_agents(coding_manuals)
    # prompts = load_prompts()
    # scores = await run_agents(agents, prompts[120:], coding_manuals)
    # parse_results(scores)

if __name__ == "__main__":
    asyncio.run(main())
