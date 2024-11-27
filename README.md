# Intimacy-with-LLMs
**AISC R&D: Intimacy with LLMs**

---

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
