"""No CLI. With no query path, evaluate the packaged fixed test set."""
from configs.config import TASK
if __name__ == '__main__':
    if TASK == 'classification':
        from src.classification import settings as c
        if c.PREDICT_INPUT is None:
            from src.classification.test import main
            cfg = c.settings()
            cfg['test_partition'] = 'Test1' if c.DATASET == 'HemoPI2_2025' else 'Test'
            main(cfg)
        else:
            from src.classification.predict import main
            main()
    elif TASK == 'regression':
        from src.regression.predict import main
        main()
    else:
        raise ValueError('Unknown TASK: ' + TASK)
