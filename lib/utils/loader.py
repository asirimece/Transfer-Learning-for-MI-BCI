
import os
import pickle
import torch
from typing import Any
from lib.logging import logger

logger = logger.get()


def load_pickle(path: str) -> Any:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Pickle file not found: {path}")
    with open(path, "rb") as f:
        logger.info(f"Loaded pickle from: {path}")
        return pickle.load(f)


def load_preprocessed_data(config) -> dict:
    path = config.mode.preprocessed_file
    return load_pickle(path)


def load_features(config, mode="offline") -> dict:
    path = config.transform.output_file if mode == "offline" else config.experiment.online_features_file
    return load_pickle(path)


def load_pretrained_model(path: str) -> dict:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Pretrained model not found: {path}")
    logger.info(f"Loading pretrained model from: {path}")
    return torch.load(path, map_location="cpu")


def load_cluster_wrapper(path: str):
    return load_pickle(path)
