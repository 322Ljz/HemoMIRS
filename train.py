"""Run with python train.py; settings live in configs/."""
from configs.config import TASK
if __name__ == '__main__':
    if TASK == 'classification':
        from src.classification.train import main
    elif TASK == 'regression':
        from src.regression.train import main
    else:
        raise ValueError('Unknown TASK: ' + TASK)
    main()
