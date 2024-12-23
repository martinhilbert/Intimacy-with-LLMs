from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain_huggingface import HuggingFacePipeline
from typing import Dict

# TODO keep track of metrics (i.e. number of parameters, model size) with each model
class ModelManager:
    """
    A class to help with loading our various LLM generations
    """

    def __init__(self, config: Dict, model_id: str):
        try:
            assert model_id in config.models
        except AssertionError:
            print(f'Invalid model type {model_id}. CHeck config.yaml for valid LLM generations')

        self.config = config
        self.model_id = model_id
        self.init_model()

    def init_model(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id)
        self.pipe = pipeline(self.config.pipeline_type, model=self.model, tokenizer=self.tokenizer, max_new_tokens=self.config.mm['max_new_tokens'])
        self.model = HuggingFacePipeline(pipeline=self.pipe)

    def get_model(self) -> HuggingFacePipeline:
        return self.model