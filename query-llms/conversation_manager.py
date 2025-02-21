from langchain.chains import ConversationChain
from model_manager import ModelManager
from typing import Dict, Tuple
import yaml
from types import SimpleNamespace

class ConversationManager:
    def __init__(self, config: Dict, mm: ModelManager):
        self.config = config
        self.mm = mm
        self.model = mm.get_model()
        self.chain = ConversationChain(llm=self.model)
        self.history = []

    def ask_question(self, question: str) -> str:
        response = self.chain.predict(input=question)
        self.history.append((question, response))
        
        return response

    def get_history(self) -> Tuple[str, str]:
        return self.history
    

if __name__ == '__main__':
    with open("config.yaml", "r") as file:
        config = yaml.safe_load(file) 

    config = SimpleNamespace(**config)
    
    mm = ModelManager(config, 'gpt2-xl')
    conv_manager = ConversationManager(config, mm)
    
    conv_manager.ask_question('What is 10 + 10?')
    
    history = conv_manager.get_history()
    
    for question, response in history:
        print(question)
        print(response)
