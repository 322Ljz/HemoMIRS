"""Adaptive Scratch HC50: edit here for CV, Full and independent Test1; no CLI."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT
SOURCE_DIR = ROOT / 'src/regression'
PIPE_DIR = ROOT
DATASET = 'HemoPI2_2025'
SEEDS = [3407]
FOLDS = [1, 2, 3, 4, 5]
RUN_MODE = 'all'  # cv / full / all
TEST_AFTER_FULL = True
FULL_EPOCH_RULE = 'median_inner_best_epoch'
TEST_SPLIT = 'Test1'
CHECKPOINT_PATH = ROOT / 'model/hemopi2_regressor.pt'
OPTIMIZER = 'AdamW'
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 32
EVAL_BATCH_SIZE = 64
MAX_EPOCHS = 100
PATIENCE = 10
LOSS = 'MSE'
SELECTION = 'minimum_inner_RMSE_strict_earlier_tie'
from configs import config as user
if user.TASK == 'regression' and user.DATASET != 'HemoPI2_2025':
    raise ValueError('Regression supports DATASET=HemoPI2_2025 only.')
DEVICE = user.DEVICE
CPU_THREADS = 2
OUTPUT_ROOT = ROOT / 'outputs/regression'
# Training refuses this frozen result tree. Set a NEW empty directory for a new run.
CV_SOURCE_ROOT = OUTPUT_ROOT  # RUN_MODE='full': completed five-fold source.
TARGET = '-log10(HC50/uM)'
RESEARCH_DATA = ROOT / 'data/HC50_Clean_Research.csv'
MEMBERS = PIPE_DIR / 'data/HemoPI2_2025/Train.csv'
SPLITS = PIPE_DIR / 'data/HemoPI2_2025/splits.json'
DATA_LOADER_SOURCE = PIPE_DIR / 'src/classification/util/data.py'
from src.classification.settings import DATASETS
from copy import deepcopy
DATA_BINDING = deepcopy(DATASETS['HemoPI2_2025'])
DATA_BINDING['tests'] = {'Test1': DATA_BINDING['tests']['Test1']}
# There is deliberately no historical classification checkpoint binding.

HISTORICAL_LOADER_SHA = {'e5c10c3484b48d190fb9934b9ba563be41e1299e628f37c27421725e9c086233'}
