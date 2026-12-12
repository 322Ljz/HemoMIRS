"""Run with python test.py; settings live in configs/."""
from configs.config import TASK
if __name__ == '__main__':
    if TASK == 'classification':
        from src.classification.test import main
    elif TASK == 'regression':
        from src.regression.test import main
    else:
        raise ValueError('Unknown TASK: ' + TASK)
    main()
