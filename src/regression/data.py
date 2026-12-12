"""Read-only official cache loading, explicit float32 targets, no global collate patch."""
import hashlib
import importlib.util

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from src.regression import settings as c

# Only the mature feature loader is reused; no external model or trainer is imported.
spec = importlib.util.spec_from_file_location('hemoing_feature_data', c.DATA_LOADER_SOURCE)
features = importlib.util.module_from_spec(spec)
spec.loader.exec_module(features)
load_splits = features.load_splits
to_device = features.to_device


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RegressionDataset(Dataset):
    """Small target adapter over the original residue Dataset, without copying caches."""
    def __init__(self, source, target):
        self.source = source
        self.target = torch.tensor(target, dtype=torch.float32)
        self.meta = source.meta
        self.available = source.available

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        record = self.source[index]
        record['label'] = self.target[index]
        return record


def load_research(partition):
    assert c.DATASET == 'HemoPI2_2025', 'This research contract is HemoPI2_2025 only'
    assert partition in ('Train', 'Test1')
    source = features.load_dataset({'data': c.DATA_BINDING}, partition)
    meta = source.meta.copy()
    research = pd.read_csv(c.RESEARCH_DATA)
    research = research[(research.Split == partition) & research.Regression_Eligible.astype(str).str.lower().eq('true')]
    assert research.Member_ID.is_unique and set(research.Member_ID) == set(meta.member_id)
    research = research.set_index('Member_ID').loc[meta.member_id].reset_index()
    assert research.Sequence.tolist() == meta.sequence.tolist()
    assert research.Label.tolist() == meta.label.tolist()
    concentration = research.HC50_uM.to_numpy(dtype=np.float64)
    assert (concentration > 0).all() and np.isfinite(concentration).all()
    target = -np.log10(concentration)
    assert np.allclose(target, research.pHC50, rtol=0, atol=1e-12)
    assert len(meta) == {'Train': 1540, 'Test1': 386}[partition]
    return RegressionDataset(source, target), meta, research, target


def collate(records):
    batch = features.collate(records)
    assert batch['labels'].dtype == torch.float32
    return batch


def make_loader(dataset, indices=None, batch_size=32, shuffle=False, seed=0):
    indices = range(len(dataset)) if indices is None else indices
    return DataLoader(Subset(dataset, list(indices)), batch_size=batch_size, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed), num_workers=0, collate_fn=collate)


def training_contract():
    keys = ['DATASET', 'OPTIMIZER', 'LEARNING_RATE', 'WEIGHT_DECAY', 'BATCH_SIZE', 'EVAL_BATCH_SIZE',
            'MAX_EPOCHS', 'PATIENCE', 'LOSS', 'SELECTION', 'TARGET', 'CPU_THREADS']
    return {**{key: getattr(c, key) for key in keys}, 'MODE': 'scratch', 'architecture': 'adaptive_scratch_v1',
            'data_sha': sha(c.RESEARCH_DATA), 'members_sha': sha(c.MEMBERS),
            'splits_sha': sha(c.SPLITS), 'loader_sha': sha(c.DATA_LOADER_SOURCE)}


def check_contract(checkpoint):
    """Check data/target/training semantics, allowing audited historical source layout."""
    expected = training_contract()
    actual = checkpoint.get('protocol', checkpoint.get('settings', {}))
    for key, value in expected.items():
        if key == 'architecture' and key not in actual:
            continue  # Historical states are additionally loaded strictly by the model.
        if key.endswith('_sha') and key not in actual:
            continue  # REG-S1 stored explicit input_sha256 instead.
        if key == 'loader_sha' and actual[key] in c.HISTORICAL_LOADER_SHA:
            continue
        assert actual[key] == value, f'Checkpoint contract differs: {key}'
    assert checkpoint['target'] == c.TARGET


def require_writable(path):
    """The existing formal trees are immutable, even if OUTPUT_ROOT is misconfigured."""
    from pathlib import Path
    resolved = Path(path).resolve()
    for name in ['R1A_fold1', 'scratch_fold1_seed42', 'scratch']:
        frozen = (c.ROOT / 'results' / name).resolve()
        assert not resolved.is_relative_to(frozen), 'Frozen results: choose a NEW OUTPUT_ROOT'
