import pickle
from lib.tl.runner import TLRunner
from omegaconf import DictConfig
from lib.mtl.train import MTLTrainer
from lib.mtl.evaluate import MTLEvaluator
from lib.tl.train import TLTrainer
from lib.tl.evaluate import TLEvaluator, OnlineTLEvaluator
from lib.pipeline.preprocess.preprocessor import Preprocessor
from lib.pipeline.features.extract import FeatureExtractor, save_features
from lib.dataset.utils import save_preprocessed_data
from lib.logging import logger

logger = logger.get()


def run(config: DictConfig) -> None:
    logger.info("==== Starting Transfer Learning Pipeline ====")

    mode_name = getattr(config.mode, "name", None)
    if mode_name == "in_session":
        run_in_session(config)
    else:
        run_transfer(config)


def run_transfer(config: DictConfig) -> None:
    logger.info("Running CROSS-SUBJECT transfer pipeline")

    
    preprocessor = Preprocessor(config)
    preprocessed_data = preprocessor.run()
    save_preprocessed_data(preprocessed_data, config.dataset.preprocessing.output_file)
    """
    
    with open("./dump/preprocessed_data_custom.pkl", "rb") as f:
          preprocessed_data = pickle.load(f)
    
    """
    features = FeatureExtractor.run(config, preprocessed_data, mode="offline")
    save_features(features, config.transform.output_file)
    
    
    trainer = MTLTrainer(config, config.model)
    mtl_wrapper = trainer.run()

    mtl_evaluator = MTLEvaluator(mtl_wrapper, config)
    mtl_evaluator.evaluate()
    
    
    tl_results = TLRunner(config).run_mode()

    tl_evaluator = TLEvaluator(tl_results, config)
    tl_evaluator.evaluate()
    

def run_in_session(config: DictConfig) -> None:
    logger.info("Running IN-SESSION transfer pipeline")

    # ---- 1. Preprocess the in-session dataset ----
    preprocessor = Preprocessor(config)
    preprocessed_data = preprocessor.run()
    save_preprocessed_data(preprocessed_data, config.dataset.preprocessing.output_file)

    """
    with open(config.transfer.in_session.data_path, "rb") as f:
        preprocessed_data = pickle.load(f)
    """
    
    features = FeatureExtractor.run(config, preprocessed_data, mode="online")
    save_features(features, config.mode.features_file)

    runner = TLRunner(config)
    tl_results = TLRunner(config).run_mode()
    OnlineTLEvaluator(runner.trainer, config, tl_results).evaluate()
