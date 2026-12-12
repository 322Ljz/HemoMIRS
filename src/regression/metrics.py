"""Shared pHC50 metrics, inference and member-level output checks."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import torch
from src.regression import settings as c
from src.regression.data import make_loader, to_device

METRICS = ['Pearson_R', 'Spearman_rho', 'R2', 'MAE', 'RMSE']


def metrics(y, prediction):
    assert np.isfinite(y).all() and np.isfinite(prediction).all()
    constant = np.std(prediction) < 1e-8
    return dict(Pearson_R=np.nan if constant else stats.pearsonr(y, prediction).statistic,
                Spearman_rho=np.nan if constant else stats.spearmanr(y, prediction).statistic,
                R2=r2_score(y, prediction), MAE=mean_absolute_error(y, prediction),
                RMSE=np.sqrt(mean_squared_error(y, prediction)))


def evaluate(model, dataset, indices, device):
    model.eval()
    predictions = []
    with torch.no_grad():
        for batch in make_loader(dataset, indices, c.EVAL_BATCH_SIZE):
            batch = to_device(batch, device)
            predictions.append(model(batch['esm'], batch['mask'], batch['structure'])[:, 0].cpu().numpy())
    prediction = np.concatenate(predictions).astype(np.float64)
    assert np.isfinite(prediction).all()
    return prediction


def frame(research, indices, prediction, seed, fold=None):
    out = research.iloc[indices][['Member_ID', 'Sequence', 'HC50_uM', 'pHC50']].copy().rename(columns={'pHC50': 'True_pHC50'})
    out['Predicted_pHC50'] = prediction
    out['Predicted_HC50_uM'] = 10.**(-prediction)
    out['Seed'] = seed
    if fold is not None:
        out['Fold'] = fold
    assert np.isfinite(out.Predicted_HC50_uM).all() and (out.Predicted_HC50_uM > 0).all()
    return out


def check_predictions(path, research, indices, seed, fold=None):
    predictions = pd.read_csv(path)
    expected = research.iloc[indices]
    assert predictions.Member_ID.is_unique and predictions.Member_ID.tolist() == expected.Member_ID.tolist()
    assert predictions.Sequence.tolist() == expected.Sequence.tolist() and predictions.Seed.eq(seed).all()
    assert np.allclose(predictions.HC50_uM, expected.HC50_uM, rtol=0, atol=1e-12)
    assert np.allclose(predictions.True_pHC50, expected.pHC50, rtol=0, atol=1e-12)
    assert np.allclose(predictions.Predicted_HC50_uM, 10.**(-predictions.Predicted_pHC50), rtol=1e-12)
    if fold is not None:
        assert predictions.Fold.eq(fold).all()
    return predictions, metrics(predictions.True_pHC50.to_numpy(), predictions.Predicted_pHC50.to_numpy())
