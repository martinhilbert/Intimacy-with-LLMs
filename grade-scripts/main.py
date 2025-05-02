from agents import Agent, Runner
from docx import Document
import pandas as pd
import io
import asyncio
from dotenv import load_dotenv
import os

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
                Imagine you are an expert in content coding through natural language processing.
                I will give you a framework to define intimacy based on the latent variable {variable}. 
                I will give you a coding manual that defines this variable. 
                Using this coding manual, manually score the following prompt(s) on their relative scores. 
                Score the prompt(s) with a single integer. 
                Format your response as a plain list of rows — one per line — like this: <prompt>,<score>

                Do not return explanations, markdown tables, or headings.
                Only return one line per prompt (lines directly on top of on another), strictly following the format: "<prompt>",<score>
                - Return the prompt EXACTLY AS GIVEN, including punctuation and capitalization. Don't make any changes to the prompt whatsoever.
                - Do not include any extra characters, bullets, markdown tables, or text explanations.
                - Do not include a header row.
                - Do not skip any prompt. Always return one line per prompt.
                - Do not include blank lines at the top or bottom.

                Example (only for format, not content):
                "Let's talk about the weather today",1
                "What's something you regret not doing?",7
                "Tell me a fun memory from last week.",5
                """
            )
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
    for key in agents.keys():
        result = await grade_prompts(agents[key], prompts, coding_manuals[key])
        scores[key] = result.final_output
    
    return scores

def parse_results(scores, output_path="scores/scores.csv"):
    dfs = []

    for variable, result_string in scores.items():
        cleaned_string = result_string.strip().replace("  ", "")
        
        df = pd.read_csv(io.StringIO(cleaned_string), header=None, names=["Prompt", variable])
        dfs.append(df)

    merged_df = dfs[0]
    for df in dfs[1:]:
        merged_df = pd.merge(merged_df, df, on="Prompt", how="outer")

    if not os.path.exists(output_path):
        merged_df.to_csv(output_path, index=False)
    else:
        merged_df.to_csv(output_path, mode='a', header=False, index=False)

async def main():
    coding_manuals = load_coding_manuals()
    agents = setup_agents(coding_manuals)
    prompts = load_prompts()
    # scores = await run_agents(agents, prompts[120:1], coding_manuals)
    # parse_results(scores)

    batch_size = 1
    total = len(prompts)

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch = prompts[start:end]
        print(f'Grading prompts {start + 1} to {end} of {total}')
        scores = await run_agents(agents, batch, coding_manuals)
        parse_results(scores)


if __name__ == "__main__":
    asyncio.run(main())