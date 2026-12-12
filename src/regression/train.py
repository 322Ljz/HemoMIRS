"""Scratch CV/OOF/Full: edit config.py; existing formal result trees are read-only."""
import os
import random
from pathlib import Path
from pprint import pformat
import numpy as np
import pandas as pd
import torch
from torch import nn
from src.regression import settings as c
from src.regression.model import ScratchAdaptiveRegressor
from src.regression.data import (load_research, load_splits, make_loader, to_device, sha,
                  training_contract, check_contract, require_writable)
from src.regression.metrics import METRICS, metrics, evaluate, frame, check_predictions


def configure():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(c.CPU_THREADS)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return torch.device('cpu' if c.DEVICE == 'cuda' and not torch.cuda.is_available() else c.DEVICE)


def fresh(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = ScratchAdaptiveRegressor().to(device)
    assert sum(p.numel() for p in model.parameters()) == 73478
    assert all(p.requires_grad for p in model.parameters())
    return model


def optimizer_for(model):
    assert c.OPTIMIZER == 'AdamW' and c.LOSS == 'MSE'
    optimizer = torch.optim.AdamW(model.parameters(), lr=c.LEARNING_RATE, weight_decay=c.WEIGHT_DECAY)
    assert {id(p) for group in optimizer.param_groups for p in group['params']} == {id(p) for p in model.parameters()}
    return optimizer


def train_epoch(model, dataset, indices, optimizer, device, epoch, seed):
    model.train()
    assert all(module.training for module in model.modules())
    loader = make_loader(dataset, indices, c.BATCH_SIZE, True, seed + epoch)
    total = 0.
    for batch in loader:
        batch = to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(batch['esm'], batch['mask'], batch['structure'])
        assert prediction.shape == (len(batch['labels']), 1)
        loss = nn.functional.mse_loss(prediction[:, 0], batch['labels'])
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
        total += loss.item() * len(prediction)
    return total / len(indices)


def save_table(table, path):
    if path.exists():
        pd.testing.assert_frame_equal(pd.read_csv(path), table.reset_index(drop=True),
                                      check_dtype=False, check_exact=False, rtol=1e-11, atol=1e-12)
    else:
        require_writable(path)
        table.to_csv(path, index=False)


def save_model(path, model, seed, meta, indices, **details):
    require_writable(path)
    assert not path.exists()
    torch.save(dict(model_state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    protocol=training_contract(), seed=seed, target=c.TARGET,
                    fit_member_ids=meta.iloc[indices].member_id.tolist(),
                    source_version={name: sha(c.SOURCE_DIR / name) if name != 'config.py' else sha(c.ROOT / 'src/regression/settings.py') for name in ['config.py', 'model.py', 'data.py', 'metrics.py', 'train.py', 'test.py']},
                    environment=dict(device=str(next(model.parameters()).device), torch=str(torch.__version__),
                                     cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version()), **details), path)


def restore(path, device):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    check_contract(saved)
    model = ScratchAdaptiveRegressor().to(device)
    model.load_state_dict(saved['model_state_dict'], strict=True)
    return model, saved


def verify_fold(folder, seed, fold, dataset, meta, research, target, split, device):
    model, saved = restore(folder / 'scratch_model.pt', device)
    assert saved['role'] == 'scratch_outer_refit'
    assert saved.get('seed', saved.get('settings', {}).get('SEED')) == seed
    assert saved.get('fold', fold) == fold
    for name, key in [('fit_member_ids', 'outer_train'), ('holdout_member_ids', 'outer_holdout'),
                      ('inner_fit_member_ids', 'inner_fit'), ('inner_validation_member_ids', 'inner_validation')]:
        assert saved[name] == meta.iloc[split[key]].member_id.tolist()
    history = pd.read_csv(folder / 'inner_history.csv')
    best, selected, stale = float('inf'), 0, 0
    for row in history.itertuples():
        if row.Inner_RMSE < best:
            best, selected, stale = row.Inner_RMSE, row.Epoch, 0
        else:
            stale += 1
        assert row.Best_Epoch == selected and (stale < c.PATIENCE or row.Epoch == len(history))
    assert selected == saved['selected_epoch'] and len(history) == saved['inner_stop_epoch']
    assert len(history) == c.MAX_EPOCHS or stale == c.PATIENCE
    predictions, values = check_predictions(folder / 'fold1_predictions.csv', research, split['outer_holdout'], seed, fold)
    assert np.allclose(evaluate(model, dataset, split['outer_holdout'], device), predictions.Predicted_pHC50, rtol=0, atol=1e-6)
    disk = pd.read_csv(folder / 'fold1_metrics.csv').iloc[0]
    assert all(np.isclose(disk[k], values[k], rtol=0, atol=1e-12, equal_nan=True) for k in METRICS)
    return dict(Seed=seed, Fold=fold, Selected_Epoch=selected, Inner_Stop_Epoch=len(history),
                Checkpoint=str(folder / 'scratch_model.pt'), Prediction=str(folder / 'fold1_predictions.csv'), **values), predictions


def train_fold(folder, seed, fold, dataset, meta, research, target, split, device):
    require_writable(folder)
    assert not folder.exists() or not any(folder.iterdir()), 'Inspect incomplete output before resuming'
    folder.mkdir(parents=True, exist_ok=True)
    inner = fresh(seed, device)
    initial = {k: v.detach().cpu().clone() for k, v in inner.state_dict().items()}
    optimizer = optimizer_for(inner)
    history, best, selected, stale = [], float('inf'), 0, 0
    for epoch in range(1, c.MAX_EPOCHS + 1):
        loss = train_epoch(inner, dataset, split['inner_fit'], optimizer, device, epoch, seed)
        values = metrics(target[split['inner_validation']], evaluate(inner, dataset, split['inner_validation'], device))
        if values['RMSE'] < best:
            best, selected, stale = values['RMSE'], epoch, 0
        else:
            stale += 1
        history.append(dict(Epoch=epoch, Train_MSE=loss, Inner_RMSE=values['RMSE'],
                            Inner_MAE=values['MAE'], Inner_Pearson_R=values['Pearson_R'], Best_Epoch=selected))
        if stale >= c.PATIENCE:
            break
    pd.DataFrame(history).to_csv(folder / 'inner_history.csv', index=False)
    del inner, optimizer
    model = fresh(seed, device)
    assert all(torch.equal(v.cpu(), initial[k]) for k, v in model.state_dict().items())
    optimizer = optimizer_for(model)
    for epoch in range(1, selected + 1):
        train_epoch(model, dataset, split['outer_train'], optimizer, device, epoch, seed)
    prediction = evaluate(model, dataset, split['outer_holdout'], device)
    save_model(folder / 'scratch_model.pt', model, seed, meta, split['outer_train'],
               role='scratch_outer_refit', fold=fold, selected_epoch=selected, inner_stop_epoch=len(history),
               holdout_member_ids=meta.iloc[split['outer_holdout']].member_id.tolist(),
               inner_fit_member_ids=meta.iloc[split['inner_fit']].member_id.tolist(),
               inner_validation_member_ids=meta.iloc[split['inner_validation']].member_id.tolist())
    frame(research, split['outer_holdout'], prediction, seed, fold).to_csv(folder / 'fold1_predictions.csv', index=False)
    pd.DataFrame([dict(Seed=seed, Fold=fold, Selected_Epoch=selected,
                       **metrics(target[split['outer_holdout']], prediction))]).to_csv(folder / 'fold1_metrics.csv', index=False)


def cross_validate(seed, dataset, meta, research, target, folds, device):
    root = c.OUTPUT_ROOT / f'seed{seed}'
    root.mkdir(parents=True, exist_ok=True)
    rows, predictions = [], []
    for fold in c.FOLDS:
        folder = root / f'fold_{fold:02d}'
        if not (folder / 'scratch_model.pt').exists():
            train_fold(folder, seed, fold, dataset, meta, research, target, folds[str(fold)], device)
        row, prediction = verify_fold(folder, seed, fold, dataset, meta, research, target, folds[str(fold)], device)
        rows.append(row)
        predictions.append(prediction)
    if set(c.FOLDS) != set(range(1, 6)):
        return
    table = pd.DataFrame(rows)
    oof = pd.concat(predictions, ignore_index=True)
    assert oof.Member_ID.is_unique and set(oof.Member_ID) == set(meta.member_id)
    oof = oof.set_index('Member_ID').loc[meta.member_id].reset_index()
    save_table(table, root / 'cv_folds.csv')
    save_table(oof, root / 'oof_predictions.csv')
    save_table(pd.DataFrame([dict(Scope='Fold_Mean', **table[METRICS].mean()),
                             dict(Scope='Fold_SD', **table[METRICS].std(ddof=1)),
                             dict(Scope='Train_OOF', **metrics(target, oof.Predicted_pHC50.to_numpy()))]), root / 'cv_summary.csv')


def full_training(seed, dataset, meta, research, target, folds, device):
    source = c.OUTPUT_ROOT / f'seed{seed}' if c.RUN_MODE == 'all' else c.CV_SOURCE_ROOT / f'seed{seed}'
    table = pd.read_csv(source / 'cv_folds.csv')
    assert len(table) == 5 and set(table.Fold) == set(range(1, 6))
    assert c.FULL_EPOCH_RULE == 'median_inner_best_epoch'
    for row in table.itertuples():
        verified, _ = verify_fold(Path(row.Checkpoint).parent, seed, row.Fold, dataset, meta, research, target, folds[str(row.Fold)], device)
        assert row.Selected_Epoch == verified['Selected_Epoch']
        assert all(np.isclose(getattr(row, key), verified[key], rtol=0, atol=1e-12, equal_nan=True) for key in METRICS)
    epochs = int(np.median(table.Selected_Epoch))
    root = c.OUTPUT_ROOT / f'seed{seed}'
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'full_model.pt').exists():
        model, saved = restore(root / 'full_model.pt', device)
        assert saved['seed'] == seed and saved['epoch'] == epochs and saved['role'] == 'scratch_full'
        assert saved['fit_member_ids'] == meta.member_id.tolist()
        assert len(pd.read_csv(root / 'full_history.csv')) == epochs
        return
    assert not (root / 'full_history.csv').exists(), 'Incomplete Full output'
    model = fresh(seed, device)
    optimizer = optimizer_for(model)
    history = []
    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, dataset, list(range(len(meta))), optimizer, device, epoch, seed)
        history.append(dict(Epoch=epoch, Train_MSE=loss))
    save_model(root / 'full_model.pt', model, seed, meta, list(range(len(meta))),
               role='scratch_full', epoch=epochs, inner_best_epochs=table.Selected_Epoch.tolist())
    restored, _ = restore(root / 'full_model.pt', device)
    assert np.array_equal(evaluate(model, dataset, list(range(64)), device), evaluate(restored, dataset, list(range(64)), device))
    pd.DataFrame(history).to_csv(root / 'full_history.csv', index=False)


def summarize():
    rows = []
    for seed in c.SEEDS:
        root = c.OUTPUT_ROOT / f'seed{seed}'
        if not (root / 'cv_summary.csv').exists():
            continue
        for row in pd.read_csv(root / 'cv_summary.csv').to_dict('records'):
            rows.append(dict(Seed=seed, **row))
        if (root / 'test1_metrics.csv').exists():
            row = pd.read_csv(root / 'test1_metrics.csv').iloc[0]
            rows.append(dict(Seed=seed, Scope='Test1', **row[METRICS].to_dict()))
    if rows:
        table, summary = pd.DataFrame(rows), []
        for scope, group in table.groupby('Scope', sort=False):
            for name, values in [('Seed_Mean', group[METRICS].mean()), ('Seed_SD', group[METRICS].std(ddof=1))]:
                summary.append(dict(Scope=scope, Statistic=name, N_Seeds=len(group), **values))
        require_writable(c.OUTPUT_ROOT)
        pd.DataFrame(summary).to_csv(c.OUTPUT_ROOT / 'multiseed_summary.csv', index=False)


def main():
    require_writable(c.OUTPUT_ROOT)  # Checked before mkdir, loading features or creating a model.
    assert c.RUN_MODE in ('cv', 'full', 'all')
    assert c.SEEDS and c.FOLDS
    assert len(c.SEEDS) == len(set(c.SEEDS)) and len(c.FOLDS) == len(set(c.FOLDS))
    assert set(c.FOLDS) <= set(range(1, 6))
    device = configure()
    dataset, meta, research, target = load_research('Train')
    folds = load_splits(c.SPLITS, meta.label)
    c.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    snapshot = c.OUTPUT_ROOT / 'config_used.py'
    if not snapshot.exists():
        snapshot.write_text((c.ROOT / 'src/regression/settings.py').read_text(encoding='utf-8') +
                            '\nRESOLVED = ' + pformat(training_contract()) + '\n', encoding='utf-8')
    for seed in c.SEEDS:
        if c.RUN_MODE in ('cv', 'all'):
            cross_validate(seed, dataset, meta, research, target, folds, device)
        if c.RUN_MODE in ('full', 'all'):
            full_training(seed, dataset, meta, research, target, folds, device)
    if c.RUN_MODE in ('full', 'all') and c.TEST_AFTER_FULL:
        from src.regression.test import evaluate_full
        test_data = load_research('Test1')
        for seed in c.SEEDS:
            evaluate_full(c.OUTPUT_ROOT / f'seed{seed}/full_model.pt', device, test_data)
    summarize()


if __name__ == '__main__':
    main()
