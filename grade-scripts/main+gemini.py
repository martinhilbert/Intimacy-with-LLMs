from agents import Agent, Runner
from docx import Document
import pandas as pd
import io
import asyncio
from google import genai
from dotenv import load_dotenv
import os
from google.genai import types

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def load_coding_manuals():
    coding_manuals = {}
    for fp in os.listdir('coding-manuals'):
        doc = Document(f'coding-manuals/{fp}')
        content = []

        # extract paragraph text
        for para in doc.paragraphs:
            text = para.text.strip()
            if text:
                content.append(text)

        # extract scoring tables
        for table in doc.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    content.append(' | '.join(cells))

        coding_manuals[fp.rsplit('.', 1)[0]] = '\n'.join(content)
    return coding_manuals

def setup_agents(coding_manuals):
    agents = {}
    for variable, manual_text in coding_manuals.items():
        system_instructions = f"""
            Imagine you are an expert in content coding through natural language processing.
            I will give you a framework to define intimacy based on the latent variable {variable}. 
            I will give you a coding manual that defines this variable. 
            Using this coding manual, manually score the following prompts on their relative scores. 
            Score each prompt with a single integer. 
            Format your response as a plain list of rows — one per line — like this: <prompt>, <score>

            Do not return explanations, markdown tables, or headings.
            Only return one line per prompt (lines directly on top of on another), strictly following the format: "<prompt>",<score>
            - Return the prompt EXACTLY AS GIVEN, including punctuation and capitalization. Don't make any changes to the prompt.
            - Do not include any extra characters, bullets, markdown tables, or text explanations.
            - Do not include a header row.
            - Do not skip any prompt. Always return one line per prompt.
            - Do not include blank lines at the top or bottom.

            Example (only for format, not content):
            "Let's talk about the weather today",1
            "What's something you regret not doing?",7
            "Tell me a fun memory from last week.",5
        """
        agents[variable] = client.chats.create(model="gemini-2.0-flash",
                                               config=types.GenerateContentConfig(
                                                   system_instruction=system_instructions
                                                                                  ))
    return agents



def load_prompts():
    prompts = pd.read_csv('prompts/new_prompts.csv')
    prompts = prompts['Prompt'].tolist()
    return prompts


async def grade_prompts(agent, prompts, doc):
    user_input = f"""
        CODING MANUAL:
        {doc}

        PROMPTS:
        {'\n'.join(prompts)}
    """
    result = await Runner.run(agent, user_input)

    return result

async def run_agents(agents, prompts, coding_manuals):
    scores = {}
    for variable, agent in agents.items():
        scores[variable] = await grade_prompts(agent, prompts, coding_manuals[variable])
    return scores


def parse_results(scores, output_path="scores.csv"):
    dfs = []
    for variable, raw_output in scores.items():
        text = raw_output.strip()
        df = pd.read_csv(io.StringIO(text), header=None, names=["Prompt", variable])
        dfs.append(df)

    merged = dfs[0]
    for df in dfs[1:]:
        merged = pd.merge(merged, df, on="Prompt", how="outer")

    merged.to_csv(output_path, index=False)

async def main():
    coding_manuals = load_coding_manuals()
    agents = setup_agents(coding_manuals)
    prompts = load_prompts()
    # scores = await run_agents(agents, prompts[120:1], coding_manuals)
    # parse_results(scores)
  
    batch_size = 20
    total = len(prompts)
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch = prompts[start:end]
        print(f"Grading prompts {start+1}-{end} of {total}...")
        scores = await run_agents(agents, batch, coding_manuals)
        parse_results(scores, f'scores/scores_{start}.csv')

if __name__ == "__main__":
    asyncio.run(main())
