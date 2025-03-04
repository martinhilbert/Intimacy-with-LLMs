
# Intimacy Scoring

This project calculates an intimacy score for text responses using machine learning and NLP techniques. It utilizes OpenAI's API for text embeddings, sentiment analysis via TextBlob, and hedging/slang frequency detection to generate a score representing the intimacy level of a given response.


## Features

- Machine Learning Model: Uses a pre-trained or newly trained linear regression model to predict intimacy scores.
- Text Embeddings: Leverages OpenAI's embedding models to measure human-likeness.
- Hedging and Slang Detection: Analyzes the frequency of hedging words and slang terms in the text.
- Sentiment Analysis: Uses TextBlob to extract sentiment polarity from the response.
- Feature-Based Scoring: Combines multiple linguistic and statistical features to derive an intimacy score.


## Requirements

Before running the script, install the required dependencies:

```python
i==0.28 sentence-transformers scikit-learn textblob joblib numpy
```
## Usage/Examples

The script includes a sample prompt and response:
```python
user_prompt = "What’s a meaningful experience you’ve had recently?"

llm_response = "A meaningful experience I’ve had was reconnecting with an old friend. We laughed and shared our vulnerabilities."

score = calculate_intimacy_score(llm_response, user_prompt)
print(f"Calculated Intimacy Score: {score}")
```



## Expected Output

```python
Calculated Intimacy Score: <some_value>
```
## Files

- bharadwaj_script.py: The main script containing the model and scoring logic.
- intimacy_ml_model.pkl: A saved machine learning model (if previously trained).
- scaler.pkl: A saved scaler for feature normalization.
## How It Works

1) Feature Extraction:

- Generates text embeddings using OpenAI API.
- Computes the frequency of hedging words and slang.
- Extracts sentiment polarity.
- Measures similarity to human examples.

2) Model Prediction:
- Uses a linear regression model trained on synthetic data.
- Normalizes feature inputs.
- Predicts an intimacy score based on extracted features.

3) Final Scoring:
- Adjusts the ML score with embedding similarity for the final output.
## Notes

- Ensure you have a valid OpenAI API key stored in google.colab.userdata under openai-key.
- Modify the sample dataset for better model accuracy if real data is available.

## License

This project is open-source and available under the
[MIT](https://choosealicense.com/licenses/mit/) License.

