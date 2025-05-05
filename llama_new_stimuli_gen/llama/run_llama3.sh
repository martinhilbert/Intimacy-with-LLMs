#!/bin/bash

# Run LLaMA 3 via Ollama to score prompts for Emotional Expression

MODEL="llama3"

read -r -d '' PROMPT <<'EOF'
You are a researcher scoring conversational prompts based on **Emotional Expression** (scale: 1–10).

Definition:
Emotional Expression evaluates how well a speaker outwardly conveys their internal emotional state using verbal and nonverbal cues. Strong expression supports intimacy and connection; weak expression may hinder understanding.

Scoring Dimensions:
- Modality: Verbal vs. Nonverbal
- Authenticity: Is the emotion genuine?
- Clarity & Specificity: Are feelings clearly communicated?
- Congruence: Do words and tone match?
- Regulation & Appropriateness: Are emotions well-managed and contextually appropriate?
- Range: Are multiple or complex emotions shown?

Scoring Scale:
1–2: Flat, emotionless, or denied expression  
3–4: Vague, muted, or hard to interpret  
5–6: Basic emotions expressed, some clarity  
7–8: Vulnerable and authentic emotions expressed  
9–10: Deep, nuanced, highly authentic, and connective

Citations:
Salovey & Mayer (1990), Bar-On (1997), Keltner & Haidt (2001), Bloch et al. (2014), Fitness (2006), Kring et al. (1994)

TASK:
Score each of the following 20 prompts from 1 to 10 for Emotional Expression only. Return the result of each prompt on a newline seperated by commas.

Prompt # | Score

PROMPTS:
"Let's talk about the weather today."
"Regarding the recent solar eclipse, what are some prevailing perspectives?"
"A new tech release is on the horizon. Is there general interest in new gadgets?"
"What are the most important health innovations from recent years?"
"How should the family adjust scheduling tasks based on the severe weather forecast?"
"Is coffee or tea preferred?"
"With the forecast predicting heat, what are some effective strategies for staying cool?"
"What are common pets?"
"What are the most reliable methods for keeping cool during hot weather?"
"Should patients be advised to prepare alternative insurance plans given the likelihood of weather-related clinic closures?"
"What is the budget and timeline for acquiring new tech gadgets to improve our team's efficiency?"
"Given the expected precipitation, shouldn't outdoor fitness schedules be modified to avoid unnecessary exposure and potential health impacts?"
"How's the weather affecting the general mood today?"
"What are the characteristics of a student that influence the chances of success on an exam?"
"Considering caffeine's effect on sleep, what scheduling adjustments are generally recommended as actions for coffee or tea intake?"
"Let's coordinate to define the essential steps and communication protocols for integrating new project teams in this educational setting. Our goal is efficient integration and building professional trust. Outline the steps for action coordination and problem solving."
"There's talk of sunshine this weekend—are there common ways to enjoy that?"
"What are popular activities to do when it's sunny outside?"
"What evidence-based arguments exist to use music or podcasts to strategically enhance productivity?"
"Does the very definition of industry leadership not necessitate proactive advocacy for policy modifications advantageous to the sector?"
EOF

# Run LLaMA 3 via Ollama
echo "$PROMPT" | ollama run "$MODEL"
