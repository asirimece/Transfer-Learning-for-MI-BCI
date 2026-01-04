import pickle
from lib.base.evaluate import BaselineEvaluator
from lib.logging import logger
from omegaconf import DictConfig, OmegaConf
from lib.pipeline.preprocess.preprocessor import Preprocessor
from lib.dataset.utils import save_preprocessed_data
from lib.base.train import BaselineTrainer

logger = logger.get()


def run(config: DictConfig) -> None: 
   logger.info("==== Starting Baseline Model Training Pipeline ====")
   
   preprocessor = Preprocessor(config)
   preprocessed_data = preprocessor.run()
   save_preprocessed_data(preprocessed_data, config.dataset.preprocessing.output_file)
   
   #with open("dump/preprocessed_source_data.pkl", "rb") as f:
          #preprocessed_data = pickle.load(f)
          
   training_results = BaselineTrainer(config).run()  

   evaluator = BaselineEvaluator(config.experiment)
   evaluator.evaluate_all(training_results)
   