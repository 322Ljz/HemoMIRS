from configs import config as user
"""新序列预测：已有ESM2缓存或真实提取，可选对齐的NetSurfP SS3。"""
import json
from pathlib import Path

import numpy as np
import torch

from src.classification import settings as config
from src.classification.extract_features import read_queries, query_features
from src.classification.util.data import ResidueDataset, make_loader, to_device
from src.classification.util.train_utils import setup_seed, load_model, create_run, save_csv


def structure_arrays(frame, offsets, path):
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig")) if path else {}
    assert not set(raw) - set(frame.member_id), "SS3中包含未知成员"
    values = np.full((offsets[-1], 17), np.nan, dtype=np.float32)
    valid = np.zeros(values.shape, dtype=bool)
    available = np.zeros(len(frame), dtype=bool)
    for i, r in frame.iterrows():
        if r.member_id in raw:
            item = raw[r.member_id]
            assert item["sequence"] == r.sequence
            scores = np.asarray(item["probabilities"], dtype=np.float32)
            assert scores.shape == (len(r.sequence), 3) and np.isfinite(scores).all()
            assert (scores >= 0).all() and (scores <= 1).all() and np.allclose(scores.sum(-1), 1, atol=2e-6, rtol=0)
            values[offsets[i]:offsets[i+1], :3] = scores
            valid[offsets[i]:offsets[i+1], :3] = True
            available[i] = True
    return values, valid, available


def main(cfg=None):
    cfg = config.settings() if cfg is None else cfg
    setup_seed(cfg["seed"], cfg["cpu_threads"])
    frame = read_queries(cfg["predict_input"])
    model, _ = load_model(cfg)
    run = create_run(cfg, "predict")
    esm, offsets = query_features(frame, cfg, run / "esm2_L246.npz")
    structure, valid, available = structure_arrays(frame, offsets, cfg["predict_ss3_json"])
    if not available.all() and not user.ALLOW_MISSING_STRUCTURE:
        raise ValueError('Missing NetSurfP SS3 for query members. Supply PREDICT_SS3_JSON or explicitly '
                         'set ALLOW_MISSING_STRUCTURE=True for the non-equivalent fallback.')
    meta = frame.assign(label=0)  # Placeholder is used only by collate; no metrics are computed for queries.
    data = ResidueDataset(meta, (esm, structure, valid, available), offsets)
    probabilities = []
    with torch.inference_mode():
        for batch in make_loader(data, batch_size=cfg["eval_batch_size"]):
            batch = to_device(batch, cfg["device"])
            logits = model(batch["esm"], batch["mask"], batch["structure"])
            probabilities.extend(logits.softmax(-1)[:, 1].cpu().tolist())
    frame["positive_probability"] = probabilities
    frame["predicted_class"] = (np.asarray(probabilities) >= cfg["threshold"]).astype(int)
    frame["structure_available"] = available
    save_csv(run / "predictions.csv", frame)
    print(f"{len(frame)}条预测保存到{run}")
    if not available.all():
        print("部分/全部序列未提供NetSurfP SS3，使用原模型的结构缺失回退。")
    return run


if __name__ == "__main__":
    main()
