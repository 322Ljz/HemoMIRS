"""从config.PREDICT_INPUT提取冻结ESM2-t6 L2/4/6；已有缓存直接读取。"""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
import torch

from src.classification import settings as config
from src.classification.util.train_utils import create_run


def read_queries(path):
    assert path is not None, "在config.py填写PREDICT_INPUT"
    path = Path(path)
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path, keep_default_na=False)
        assert "sequence" in frame
        ids = frame.member_id.tolist() if "member_id" in frame else [f"query_{i+1}" for i in range(len(frame))]
        sequences = frame.sequence.tolist()
    else:
        pairs = []
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                pairs.append([line[1:].strip(), ""])
            else:
                assert pairs, "FASTA需要先有标题行"
                pairs[-1][1] += line
        ids, sequences = zip(*pairs) if pairs else ([], [])
    frame = pd.DataFrame({"member_id": ids, "sequence": [s.strip().upper() for s in sequences]})
    assert len(frame) and frame.member_id.is_unique and frame.member_id.astype(str).ne("").all()
    assert frame.sequence.str.fullmatch("[ACDEFGHIKLMNPQRSTVWY]+").all(), "只接受非空AA20序列"
    frame["sequence_sha256"] = [hashlib.sha256(s.encode()).hexdigest() for s in frame.sequence]
    return frame


def query_features(frame, cfg, output):
    cached = cfg["predict_esm_cache"]
    if cached:
        with np.load(cached, allow_pickle=False) as values:
            assert values["member_ids"].tolist() == frame.member_id.tolist()
            assert values["sequence_sha256"].tolist() == frame.sequence_sha256.tolist()
            offsets, esm = values["offsets"].copy(), values["values"].copy()
        assert np.diff(offsets).tolist() == frame.sequence.str.len().tolist()
        assert esm.shape == (offsets[-1], 3, 320) and esm.dtype == np.float32 and np.isfinite(esm).all()
        return esm, offsets

    from transformers import AutoTokenizer, AutoModel
    source = str(cfg["esm_model_dir"])
    local_only = Path(source).is_dir()
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=local_only, clean_up_tokenization_spaces=False)
    encoder = AutoModel.from_pretrained(source, local_files_only=local_only, use_safetensors=True,
                                        add_pooling_layer=False).to(cfg["device"]).eval()
    encoder.requires_grad_(False)
    assert (encoder.config.hidden_size, encoder.config.num_hidden_layers) == (320, 6)
    max_length = encoder.config.max_position_embeddings - tokenizer.pad_token_id - 3
    assert frame.sequence.str.len().max() <= max_length, f"ESM2允许最多{max_length}个残基，未自动截断"
    residues = []
    with torch.inference_mode():
        for start in range(0, len(frame), cfg["feature_batch_size"]):
            seqs = frame.sequence.iloc[start:start + cfg["feature_batch_size"]].tolist()
            tokens = tokenizer(seqs, padding=True, truncation=False, return_tensors="pt", add_special_tokens=True)
            for ids, mask, seq in zip(tokens.input_ids, tokens.attention_mask, seqs):
                expected = [tokenizer.cls_token_id, *tokenizer.convert_tokens_to_ids(list(seq)), tokenizer.eos_token_id]
                assert ids[mask.bool()].tolist() == expected, "Tokenizer没有保持逐残基顺序"
            hidden = encoder(**tokens.to(cfg["device"]), output_hidden_states=True).hidden_states
            # Remove BOS/EOS: [L,3,320], hidden_states[0] is the embedding layer.
            residues.extend(torch.stack([hidden[k][i, 1:len(seq)+1] for k in (2, 4, 6)], dim=1).float().cpu().numpy()
                            for i, seq in enumerate(seqs))
    offsets = np.r_[0, np.cumsum(frame.sequence.str.len())].astype(np.int64)
    esm = np.concatenate(residues, axis=0)
    np.savez_compressed(output, member_ids=frame.member_id.to_numpy(str),
                        sequence_sha256=frame.sequence_sha256.to_numpy(str), offsets=offsets, values=esm)
    return esm, offsets


def main(cfg=None):
    cfg = config.settings() if cfg is None else cfg
    frame = read_queries(cfg["predict_input"])
    run = create_run(cfg, "extract_features")
    query_features(frame, cfg, run / "esm2_L246.npz")
    print("已读取已有缓存" if cfg["predict_esm_cache"] else f"真实ESM2特征已保存到{run / 'esm2_L246.npz'}")
    return run


if __name__ == "__main__":
    main()
