"""Read a Full checkpoint and replay Test1; never import a training entry point."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
import torch
from src.regression import settings as c
from src.regression.model import ScratchAdaptiveRegressor
from src.regression.data import load_research, check_contract, require_writable
from src.regression.metrics import METRICS, metrics, evaluate, frame, check_predictions


def evaluate_full(path, device, loaded=None):
    path = Path(path).resolve()
    saved = torch.load(path, map_location='cpu', weights_only=False)
    check_contract(saved)
    assert saved['role'] == 'scratch_full'
    members = pd.read_csv(c.MEMBERS)
    assert saved['fit_member_ids'] == members.member_id.tolist()
    assert len(saved['inner_best_epochs']) == 5 and saved['epoch'] == int(np.median(saved['inner_best_epochs']))
    dataset, meta, research, target = load_research('Test1') if loaded is None else loaded
    assert not set(meta.member_id) & set(members.member_id)
    model = ScratchAdaptiveRegressor().to(device)
    model.load_state_dict(saved['model_state_dict'], strict=True)
    prediction = evaluate(model, dataset, list(range(len(meta))), device)
    values = metrics(target, prediction)
    out = c.ROOT / 'outputs/regression_test' / f'seed{saved["seed"]}'
    out.mkdir(parents=True, exist_ok=True)
    prediction_path = out / 'test1_predictions.csv'
    metrics_path = out / 'test1_metrics.csv'
    if prediction_path.exists():
        old, old_metrics = check_predictions(prediction_path, research, list(range(len(meta))), saved['seed'])
        assert np.allclose(old.Predicted_pHC50, prediction, rtol=0, atol=1e-6)
        disk = pd.read_csv(metrics_path).iloc[0]
        assert all(np.isclose(values[k], disk[k], rtol=0, atol=1e-6, equal_nan=True) for k in METRICS)
        assert all(np.isclose(old_metrics[k], disk[k], rtol=0, atol=1e-12, equal_nan=True) for k in METRICS)
    else:
        require_writable(prediction_path)
        assert not metrics_path.exists(), 'Incomplete Test output'
        frame(research, list(range(len(meta))), prediction, saved['seed']).to_csv(prediction_path, index=False)
        pd.DataFrame([dict(Seed=saved['seed'], N=len(meta), Full_Epoch=saved['epoch'], Checkpoint=str(path), **values)]).to_csv(metrics_path, index=False)
    print(f'Test1 strict restore/replay PASS Seed{saved["seed"]}: {values}', flush=True)
    return values


def main():
    assert c.TEST_SPLIT == 'Test1'
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(c.CPU_THREADS)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device('cpu' if c.DEVICE == 'cuda' and not torch.cuda.is_available() else c.DEVICE)
    paths = [Path(c.CHECKPOINT_PATH)] if c.CHECKPOINT_PATH is not None else [c.OUTPUT_ROOT / f'seed{seed}/full_model.pt' for seed in c.SEEDS]
    loaded = load_research('Test1')
    for path in paths:
        evaluate_full(path, device, loaded)


if __name__ == '__main__':
    main()
