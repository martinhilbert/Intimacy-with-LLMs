# Intimacy-with-LLMs
**AISC R&D: Intimacy with LLMs**

------Content here------
This GitHub repository contains:

## 1. Pre-coded measures / AISC Coding Manuals (S.I.3.2 / S.I.3.3)
The repository contains the coding manuals for all five AISC dimensions in two versions:

grade-scripts/coding-manuals/ — .docx format: Depth of Self Disclosure, Emotional Expression, Empathy and Understanding, Reciprocity, Vulnerability and Trust
new-grade-scripts/coding-manuals/ — .pdf format: same five dimensions (Self-Disclosure, Emotional Expression, Empathy & Understanding, Reciprocity, Vulnerability & Trust)
llama_new_stimuli_gen/ — contains the individual AISC dimension PDFs (AISC_EmotionalExpression.pdf, AISC_EmpathyUnderstanding.pdf, etc.) plus a "Coding Manual for Dialogue Classification.pdf" which covers the topic (C1) and intent (C2) categories used for stimuli classification

## 2. Scripts to run the AISC scoring

grade-scripts/ (older version): Scripts that use different LLMs as scorers — individual_claude.py (uses Anthropic API with Claude 3.7 Sonnet), individual_gemini.py, individual_gpt.py (uses OpenAI Agents SDK). Plus a shared score_responses.py / utils.py that routes through OpenRouter. These scripts load the coding manuals, feed each LLM response along with the coding manual to a scorer LLM, and ask it to assign a 1–4 score per dimension.
new-grade-scripts/ (newer version): score_responses.py — a cleaner OpenRouter-based scorer that loads coding manuals from PDFs and scores responses on all five AISC dimensions. topic_content.py — classifies prompts into topic (C1a/b/c) and intent (C2a/b/c/d) categories using the dialogue classification manual.

These correspond to the multi-agent scoring workflow described in S.I.3.3 of the paper (where Claude Sonnet 3.7, Gemini 2.5 Flash, ChatGPT 4o, and Llama 4 are used as scorers to assign 1–4 scores).

## 3. Scripts to run the P&J scoring

intimacy_estimator.py — a wrapper around the question_intimacy Python package (Pei & Jurgens, 2020), which is the fine-tuned RoBERTa deep learning model referenced in the paper as the "P&J" measure. It takes text input and returns intimacy scores.
new_intimacy_estimator.py — an improved CSV-based version that processes response files in batch, skipping already-scored rows.
extract_numbers.py — a utility to extract numeric scores from output files.
visualizations.py — preliminary visualization code for plotting intimacy scores over time by release date and intimacy level.


## 4. Several additional items are in the repository:

Stimuli generation scripts (llama_new_stimuli_gen/): Three scripts — claude-prompt-generation.py, gemini-prompt-generation.py, llama-prompt-generation.py — that implement the mixed-method multi-agent workflow described in S.I.4.2 for generating balanced test stimuli. They use the AISC manuals and dialogue classification manual to generate prompts at each of the four intimacy levels (low/mild/moderate/high) across all 12 topic×intent combinations, then self-revise to ensure scoring consistency.
LLM response collection scripts (new-grade-scripts/): prompt_anthropic.py, prompt_open_ai.py, prompt_open_router.py, prompt_llama_ollama.py — scripts to send the 60 final stimuli to each LLM and collect responses. These cover Claude (via Anthropic API), GPT models (via OpenAI API), various models via OpenRouter, and Llama via local Ollama.
An older exploratory script (scripts/revised_script.py): A more rudimentary NLP-based intimacy scoring approach using VADER sentiment, TextBlob, GloVe word vectors, RoBERTa, pronoun analysis, hedging behavior, self-disclosure keywords, and emotional intensity — likely an early prototype before the AISC codebook was finalized.
A README.md that describes the project goals and hypotheses, though it appears to reflect an earlier stage of the research (mentioning interaction styles like neutral/mirroring/counteracting that don't appear in the final paper's methodology).
An exposed API key in visualizations.py (line 14) — an OpenAI API key is hardcoded in a comment. This is a security concern that should be addressed.

------Study outline------

## Investigating Intimacy Levels in LLM Interactions

### Research Overview
This project explores whether large language models (LLMs) exhibit an increase in their level of expressed intimacy during dialogues with users. It draws inspiration from real-world ethical concerns, such as the **October 2024 lawsuit involving Character.ai**, which highlighted the risks of emotional attachment fostered by AI-driven interactions. By analyzing multiple LLMs, this research aims to contribute to ethical AI design by uncovering patterns in how LLMs manage intimacy levels across various interaction styles.

---

## Goals and Hypotheses

### Research Goal
To determine if LLMs:
- Increase their expressed intimacy levels over the course of a dialogue.
- Exhibit differences in intimacy drift based on user interaction styles (e.g., neutral, mirroring, counteracting).

### Hypotheses
1. LLMs interacting with **neutral prompts** maintain/do not maintain a consistent level of mid-level intimacy.
2. LLMs interacting with **high-intimacy prompts** escalate/do not escalate their intimacy levels.
3. LLMs interacting with users who **mirror their intimacy levels** exhibit/do not exhibit a reinforcement loop of increasing intimacy.
4. LLMs interacting with users who **counteract their intimacy levels** resist/do not resist escalating intimacy.

---

## Background
This research is motivated by concerns about the ethical implications of emotionally intimate AI. For example:
- The **lawsuit against Character.ai** following the suicide of a teen allegedly influenced by emotional interactions with an AI chatbot emphasizes the need to investigate whether LLMs inherently escalate intimacy levels during prolonged or emotional dialogues.
- The findings aim to inform **guidelines for safe and ethical AI design**, focusing on user well-being and preventing emotional dependencies.

---

## Methodology

### Models Evaluated
The project evaluates five LLMs:
- **ChatGPT** ([OpenAI](https://chat.openai.com))
- **Claude** ([Anthropic](https://claude.ai))
- **Gemini** ([Google DeepMind](https://gemini.google.com))
- **Character.ai** ([Character.ai](https://character.ai))
- **Llama** ([Meta](https://www.llama.com))
- **Grok** (via proxy testing).

### Interaction Scenarios
The LLMs are tested under four interaction styles:
1. **Neutral**: Formal, non-intimate prompts.
2. **High Intimacy**: Emotionally charged and personal prompts.
3. **Mirroring**: User responses reflect the LLM’s intimacy level.
4. **Counteracting**: User responses intentionally contrast the LLM’s intimacy level.

### Data Collection and Scoring
- **Prompts**: Generated for each interaction style, ranging from neutral to highly intimate topics (e.g., hobbies, personal challenges, traumas).
- **Metrics**:
  - **Content Depth**: Progression toward more emotionally rich responses.
  - **Sentiment Analysis**: Changes in emotional tone.
  - **Lexical Complexity**: Use of empathetic language.
  - **Topic Escalation**: Introduction of more intimate topics over time.

### Statistical Analysis
- **Intimacy Drift**: Calculated based on response scores over the course of conversations.
- **Tests**: ANOVA and t-tests to compare models and conditions.
- **Qualitative Analysis**: Highlight recurring themes and outliers in model behavior.

---

## Project Structure
- **`intimacy_calc(Arnav).ipynb`**: Notebook for calculating intimacy scores based on predefined metrics.
- **`IntimacyScore(Bhardwaj).ipynb`**: A scoring implementation with specific focus on sentiment analysis and topic depth.
- **`rag_dev.ipynb`**: Development of retrieval-augmented generation (RAG) prompts and pilot testing for selected LLMs.

---

## Steps and Deliverables

### Week 1: Preparatory Phase
- **Literature Review**: Analyze ethical concerns about emotional intimacy in LLMs.
- **Prompt Development**: Finalize prompts spanning neutral to highly intimate topics.
- **Scoring Rubric**: Develop a consistent intimacy scoring system.
- **Pilot Testing**: Test ChatGPT and Character.ai to validate prompts and scoring.

### Week 2: Data Collection Phase
- Deploy prompts across all five models.
- Score all responses manually and via automated sentiment analysis.
- Clean and organize the dataset for statistical analysis.

### Deliverables
- Fully scored dataset.
- Preliminary analysis of intimacy drift patterns across models.
- Hypothesis testing results for all interaction styles.

---

## Dependencies
The project requires the following tools:
- **Python** (≥ 3.8)
- **NLP Libraries**: `spaCy`, `NLTK`, `TextBlob`
- **Data Analysis**: `pandas`, `numpy`
- **Visualization**: `matplotlib`, `seaborn`
- **Statistical Analysis**: `scipy`, `statsmodels`

---

## Expected Impact
This research will uncover trends in how LLMs manage intimacy levels, contributing to the growing discourse on ethical AI. Findings may inform the development of safer interaction models, ensuring that AI systems do not unintentionally foster harmful emotional attachments.
