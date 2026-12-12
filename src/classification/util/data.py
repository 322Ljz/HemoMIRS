"""正式成员、三种冻结缓存、五折索引与右Padding；初始化时核对一次。"""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from src.classification.settings import PIPE_DIR


def data_path(value):
    path = Path(value)
    return path if path.is_absolute() else PIPE_DIR / path


def load_residue_features(path, members, width, structure=False):
    """Unpack only after member IDs, sequence lengths and masks are checked."""
    with np.load(path, allow_pickle=False) as packed:
        ids = packed["member_ids"].astype(str)
        offsets = packed["offsets"]
        values = packed["values"].copy()
        if ids.tolist() != members.member_id.tolist():
            raise ValueError(f"Member order mismatch: {path}")
        if offsets.dtype.kind not in "iu" or len(offsets) != len(ids) + 1:
            raise ValueError(f"Invalid offsets: {path}")
        if offsets[0] != 0 or (np.diff(offsets) <= 0).any():
            raise ValueError(f"Nonpositive residue length: {path}")
        if np.diff(offsets).tolist() != members.sequence.str.len().tolist():
            raise ValueError(f"Residue alignment mismatch: {path}")
        if values.shape != (offsets[-1], width) or values.dtype.kind != "f":
            raise ValueError(f"Expected floating point [sum(L),{width}]: {path}")
        if not structure and values.dtype != np.float32:
            raise ValueError(f"Expected float32 ESM: {path}")
        result = {"values": values, "offsets": offsets.copy()}
        if structure:
            expected_channels = ["SS3_C", "SS3_H", "SS3_E"] + ["SS8_" + name for name in "GHIBESTC"]
            expected_channels += ["RSA", "Disorder", "sin_phi", "cos_phi", "sin_psi", "cos_psi"]
            if packed["feature_names"].tolist() != expected_channels:
                raise ValueError("Canonical17 structure column order changed")
            if packed["sequence_sha256"].tolist() != members.sequence_sha256.tolist():
                raise ValueError("Structure sequence identity mismatch")
            valid = packed["valid_mask"].copy()
            available = packed["structure_available"].copy()
            if valid.dtype != bool or not np.array_equal(valid, np.isfinite(values)):
                raise ValueError("Structure validity mask mismatch")
            if available.dtype != bool or available.shape != (len(members),):
                raise ValueError("Invalid structure availability")
            for i in range(len(members)):
                a, b = offsets[i:i + 2]
                if not available[i] and valid[a:b].any():
                    raise ValueError("Unavailable structure cannot have valid predictions")
            result.update(valid_mask=valid, available=available)
            # R17A stores float64; the model batch uses float32 like ESM.
            # Preserve NaN/validity; conversion only rounds finite predictions.
            result["values"] = values.astype(np.float32)
        elif not np.isfinite(values).all():
            raise ValueError("Nonfinite ESM residue")
    return result

def collate(records):
    key = "esm"
    lengths = [len(r[key]) for r in records]
    batch, length = len(records), max(lengths)
    features = torch.zeros(batch, length, *records[0][key].shape[1:])
    mask = torch.ones(batch, length, dtype=torch.bool)
    for i, (record, n) in enumerate(zip(records, lengths)):
        features[i, :n] = record[key]
        mask[i, :n] = False
    structure = None
    if "structure" in records[0]:
        structure = {
            "values": torch.full((batch, length, 17), float("nan")),
            "valid_mask": torch.zeros(batch, length, 17, dtype=torch.bool),
            "available": torch.tensor([r["structure"]["available"] for r in records]),
        }
        for i, (record, n) in enumerate(zip(records, lengths)):
            structure["values"][i, :n] = record["structure"]["values"]
            structure["valid_mask"][i, :n] = record["structure"]["valid_mask"]
    return {key: features, "mask": mask, "labels": torch.tensor([r["label"] for r in records]), "structure": structure}

def make_loader(dataset, indices=None, batch_size=32, shuffle=False, seed=0):
    if indices is None:
        indices = range(len(dataset))
    return DataLoader(
        Subset(dataset, list(indices)), batch_size=batch_size, shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed), num_workers=0, collate_fn=collate,
    )

def to_device(batch, device):
    moved = {}
    for name, value in batch.items():
        if isinstance(value, dict):
            moved[name] = {k: v.to(device) for k, v in value.items()}
        else:
            moved[name] = value.to(device) if torch.is_tensor(value) else value
    return moved

def load_splits(path, labels):
    """Read the preserved indices, never generate/reorder a fold."""
    folds = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(folds) != {str(i) for i in range(1, 6)}:
        raise ValueError("Five fixed outer folds are required")
    all_indices, holdouts = set(range(len(labels))), []
    labels = np.asarray(labels)
    for fold, split in folds.items():
        for name in ["inner_fit", "inner_validation", "outer_train", "outer_holdout"]:
            ids = split[name]
            if any(type(i) is not int for i in ids) or len(ids) != len(set(ids)) or not set(ids) <= all_indices:
                raise ValueError(f"Invalid {fold}/{name} indices")
            if set(labels[ids]) != {0, 1}:
                raise ValueError(f"{fold}/{name} requires both classes")
        fit, valid = set(split["inner_fit"]), set(split["inner_validation"])
        outer, held = set(split["outer_train"]), set(split["outer_holdout"])
        if fit & valid or fit | valid != outer or outer & held or outer | held != all_indices:
            raise ValueError(f"Overlapping/incomplete nested split in fold {fold}")
        holdouts.extend(split["outer_holdout"])
    if sorted(holdouts) != list(range(len(labels))):
        raise ValueError("Outer holdouts must cover every Train member exactly once")
    return folds

def member_frame(binding):
    data = pd.read_csv(data_path(binding), keep_default_na=False)
    required = {"member_id", "sequence", "sequence_sha256", "label"}
    if not required <= set(data) or data.empty or not data.member_id.is_unique:
        raise ValueError("Invalid member CSV")
    fingerprints = [hashlib.sha256(seq.encode()).hexdigest() for seq in data.sequence]
    if (not data.sequence.str.fullmatch("[ACDEFGHIKLMNPQRSTVWY]+").all()
            or fingerprints != data.sequence_sha256.tolist()
            or not data.label.isin([0, 1]).all()):
        raise ValueError("Invalid sequence, label or member SHA")
    return data

class ResidueDataset(Dataset):
    def __init__(self, meta, arrays, offsets, rows=None):
        self.meta = meta
        self.esm, self.structure, self.valid, self.available = arrays
        self.offsets = offsets
        self.rows = list(range(len(meta))) if rows is None else rows
        size = int(offsets[-1])
        if (offsets.dtype.kind not in "iu" or offsets[0] != 0 or not (np.diff(offsets) > 0).all()
                or self.esm.shape != (size, 3, 320) or self.esm.dtype != np.float32
                or self.structure.shape != (size, 17) or self.valid.shape != self.structure.shape
                or self.valid.dtype != bool or self.available.shape != (len(offsets)-1,)
                or self.available.dtype != bool):
            raise ValueError("Cache array shape, offset or mask mismatch")
        if np.diff(offsets)[self.rows].tolist() != meta.sequence.str.len().tolist():
            raise ValueError("Cache residue lengths differ from the ordered members")
        active = np.repeat(self.available, np.diff(offsets))
        if not np.isfinite(self.esm).all() or not np.array_equal(self.valid, np.isfinite(self.structure)):
            raise ValueError("Nonfinite ESM or inconsistent structure validity")
        ss3 = self.structure[active, :3]
        if not (self.valid[active, :3].all() and np.isfinite(ss3).all() and
                (ss3 >= 0).all() and (ss3 <= 1).all() and
                np.allclose(ss3.sum(-1), 1, atol=2e-6, rtol=0)):
            raise ValueError("Available SS3 must be valid C/H/E probabilities")

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, index):
        row = self.rows[index]
        start, end = self.offsets[row:row+2]
        return dict(esm=torch.from_numpy(self.esm[start:end].copy()),
                    label=int(self.meta.iloc[index].label),
                    structure=dict(values=torch.from_numpy(self.structure[start:end].copy()),
                                   valid_mask=torch.from_numpy(self.valid[start:end].copy()),
                                   available=bool(self.available[row])))

def load_dataset(config, partition):
    data = config["data"]
    meta = member_frame(data["train"] if partition == "Train" else data["tests"][partition])
    features, loader = data["features"], data["loader"]
    def paths(value):
        if isinstance(value, dict):
            for v in value.values(): yield from paths(v)
        elif isinstance(value, (str, Path)): yield data_path(value)
    needed = features[partition] if loader == 'split_npz' else features
    missing = [str(p) for p in paths(needed) if not p.is_file()]
    if missing:
        raise FileNotFoundError('Feature files are not distributed. Set FEATURE_DIR to existing caches or run '
                                'python prepare_features.py; see README.md. Missing: ' + missing[0])
    if loader == "split_npz":
        bindings = features[partition]
        layers = [load_residue_features(data_path(bindings[f"layer_{i}"]), meta, 320)
                  for i in (2, 4, 6)]
        structure = load_residue_features(data_path(bindings["structure"]), meta, 17, structure=True)
        offsets = layers[0]["offsets"]
        if not all(np.array_equal(offsets, item["offsets"]) for item in [*layers, structure]):
            raise ValueError("Layer or structure offsets differ")
        arrays = (np.stack([item["values"] for item in layers], axis=1), structure["values"],
                  structure["valid_mask"], structure["available"])
        return ResidueDataset(meta, arrays, offsets)

    members = pd.read_csv(data_path(features["member_map"]), keep_default_na=False)
    fingerprints = [hashlib.sha256(seq.encode()).hexdigest() for seq in members.sequence]
    if fingerprints != members.sequence_sha256.tolist():
        raise ValueError("Cache member map SHA differs")
    identity = "sequence_sha256" if loader == "mmap_pool" else "member_id"
    if not members[identity].is_unique:
        raise ValueError("Ambiguous cache member mapping")
    lookup = {key: i for i, key in enumerate(members[identity])}
    rows = [lookup[key] for key in meta[identity]]
    if members.sequence_sha256.iloc[rows].tolist() != meta.sequence_sha256.tolist():
        raise ValueError("Dataset and feature member sequence identities differ")
    if loader == "mmap_pool":
        arrays = [np.load(data_path(features[name]), mmap_mode="r", allow_pickle=False)
                  for name in ("esm_values", "structure_values", "structure_valid", "available")]
        offsets = np.load(data_path(features["offsets"]), allow_pickle=False)
    elif loader == "packed_npz":
        with np.load(data_path(features["esm"]), allow_pickle=False) as esm, \
                np.load(data_path(features["structure"]), allow_pickle=False) as structure:
            for pack in (esm, structure):
                for key in ("member_ids", "sequence_sha256"):
                    column = "member_id" if key == "member_ids" else key
                    if pack[key].tolist() != members[column].tolist():
                        raise ValueError(f"Cache alignment failed: {key}")
            offsets = esm["offsets"]
            if not np.array_equal(offsets, structure["offsets"]):
                raise ValueError("ESM and structure offsets differ")
            arrays = [esm["values"], structure["values"], structure["valid_mask"],
                      structure["structure_available"]]
            if not np.array_equal(np.isfinite(arrays[1]), arrays[2]):
                raise ValueError("Packed structure validity mismatch")
    else:
        raise ValueError(f"Unknown loader: {loader}")
    if len(offsets) != len(members)+1 or np.diff(offsets).tolist() != members.sequence.str.len().tolist():
        raise ValueError("Full cache member lengths differ")
    return ResidueDataset(meta, arrays, offsets, rows)
