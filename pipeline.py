from typing import Dict, Any, Tuple
import yaml
import os

class DataLoader:
    """
    A class to load and preprocess data
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize train, test, and validation datasets

        Args:
            config (dict): Project configuration
        """

        self.config = config
        self.root_dir = config['dataset']['root_dir']
        self.train_dir = os.path.join(self.root_dir, config['dataset']['train_dir'])
        self.test_dir = os.path.join(self.root_dir, config['dataset']['test_dir'])
        self.val_dir = os.path.join(self.root_dir, config['dataset']['val_dir'])

        self.train_data = self.load_data(self.train_dir)
        self.test_data = self.load_data(self.test_dir)
        self.val_data = self.load_data(self.val_dir)
    
    def load_data(self, fp: str) -> Tuple[str, float]:
        """
        Load data from filepaths
        """

        with open(fp, 'r') as f:
            content = f.read()
        
        questions, scores = [], []
        for item in content.split('\n'):
            item = item.split('\t')
            
            if len(item) == 2:
                question, score = item[0], item[1]
            
            questions.append(question)
            scores.append(float(score))
        
        return questions, scores

if __name__ == '__main__':
    with open('config.yaml', 'r') as f:
        config = yaml.load(f, Loader=yaml.SafeLoader)
    
    loader = DataLoader(config)

        