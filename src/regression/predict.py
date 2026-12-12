from configs import config as user
"""Regression for fixed Test1 or user queries; no classification weights used."""
from datetime import datetime
from pathlib import Path
from uuid import uuid4
import numpy as np
import torch
from src.regression import settings as c
from src.classification import settings as query_config
from src.regression.model import ScratchAdaptiveRegressor
from src.regression.data import check_contract
from src.classification.extract_features import read_queries, query_features
from src.classification.predict import structure_arrays
from src.classification.util.data import ResidueDataset, make_loader, to_device

def main():
    if query_config.PREDICT_INPUT is None:
        from src.regression.test import main as fixed_test
        return fixed_test()
    torch.set_num_threads(c.CPU_THREADS)
    device = torch.device(c.DEVICE)
    saved = torch.load(c.CHECKPOINT_PATH, map_location='cpu', weights_only=False)
    check_contract(saved)
    assert saved['role'] == 'scratch_full'
    model = ScratchAdaptiveRegressor().to(device).eval()
    model.load_state_dict(saved['model_state_dict'], strict=True)
    frame = read_queries(query_config.PREDICT_INPUT)
    out = c.ROOT / 'outputs/regression_queries' / (datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:6])
    out.mkdir(parents=True, exist_ok=False)
    cfg = query_config.settings(); cfg['device'] = str(device)
    esm, offsets = query_features(frame, cfg, out/'esm2_L246.npz')
    structure, valid, available = structure_arrays(frame, offsets, query_config.PREDICT_SS3_JSON)
    if not available.all() and not user.ALLOW_MISSING_STRUCTURE:
        raise ValueError('Missing NetSurfP SS3 for query members. Supply PREDICT_SS3_JSON or explicitly '
                         'set ALLOW_MISSING_STRUCTURE=True for the non-equivalent fallback.')
    dataset = ResidueDataset(frame.assign(label=0), (esm, structure, valid, available), offsets)
    predictions = []
    with torch.inference_mode():
        for batch in make_loader(dataset, batch_size=c.EVAL_BATCH_SIZE):
            batch = to_device(batch, device)
            predictions.extend(model(batch['esm'], batch['mask'], batch['structure']).reshape(-1).cpu().tolist())
    frame['Predicted_pHC50'] = predictions
    frame['Predicted_HC50_uM'] = np.power(10., -np.asarray(predictions))
    frame['structure_available'] = available
    frame.to_csv(out/'predictions.csv', index=False)
    print(out)
