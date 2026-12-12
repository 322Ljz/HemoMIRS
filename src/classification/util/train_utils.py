"""Seed、单轮训练、固定评价、严格恢复与简单Run输出。"""
import os
import random
import shutil
from datetime import datetime
from pathlib import Path
from pprint import pformat
from uuid import uuid4

import numpy as np
import pandas as pd
import torch

from src.classification.settings import PIPE_DIR, PROJECT_DIR
from src.classification.model import Model
from src.classification.util.data import make_loader, to_device, member_frame
from src.classification.util.metrics import calculate_metrics, classification_loss


def setup_seed(seed, cpu_threads=2):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(cpu_threads)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def optimizer_for(model, cfg):
    assert cfg["optimizer"] == "AdamW" and cfg["scheduler"] is None
    return torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])


def train_epoch(model, loader, optimizer, device):
    model.train()
    total, count = 0.0, 0
    for batch in loader:
        batch = to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch["esm"], batch["mask"], batch["structure"])
        loss = classification_loss(logits, batch["labels"])
        assert torch.isfinite(loss), "Nonfinite training loss"
        loss.backward()
        optimizer.step()
        total += float(loss.detach()) * len(batch["labels"])
        count += len(batch["labels"])
    return total / count


@torch.no_grad()
def evaluate(model, dataset, cfg, indices=None):
    model.eval()
    probabilities, labels, loss_sum = [], [], 0.0
    for batch in make_loader(dataset, indices, cfg["eval_batch_size"]):
        batch = to_device(batch, cfg["device"])
        logits = model(batch["esm"], batch["mask"], batch["structure"])
        probabilities.extend(logits.softmax(-1)[:, 1].cpu().tolist())
        labels.extend(batch["labels"].cpu().tolist())
        loss_sum += float(classification_loss(logits, batch["labels"])) * len(batch["labels"])
    p, y = np.asarray(probabilities), np.asarray(labels)
    metrics = calculate_metrics(y, p, cfg["threshold"])
    clipped = np.clip(p, np.finfo(float).eps, 1 - np.finfo(float).eps)
    metrics["CrossEntropy"] = float(-(y * np.log(clipped) + (1-y) * np.log1p(-clipped)).mean())
    metrics["CrossEntropy_Logits"] = loss_sum / len(y)
    return p, metrics


def prediction_frame(dataset, probabilities, cfg, indices=None, **columns):
    ids = list(range(len(dataset))) if indices is None else list(indices)
    frame = dataset.meta.iloc[ids].copy().reset_index(drop=True)
    assert len(frame) == len(probabilities)
    frame["true_label"] = frame.label
    frame["positive_probability"] = probabilities
    frame["predicted_class"] = (np.asarray(probabilities) >= cfg["threshold"]).astype(int)
    for key, value in columns.items():
        frame[key] = value
    return frame


def save_csv(path, values):
    pd.DataFrame(values).to_csv(path, index=False, encoding="utf-8-sig", float_format="%.17g")


def save_checkpoint(path, model, optimizer, epoch, cfg, members, **details):
    torch.save(dict(model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                    epoch=epoch, config=cfg, fit_member_ids=list(members),
                    torch_rng_state=torch.get_rng_state(), **details), path)


def load_model(cfg):
    assert cfg["checkpoint"] is not None, "在config.py填写CHECKPOINT_PATH，或选择已有权重的Seed"
    saved = torch.load(cfg["checkpoint"], map_location="cpu", weights_only=False)
    original = saved["config"]
    assert original["seed"] == cfg["seed"], "Seed与Checkpoint不一致"
    assert original["model"] == cfg["model"], "模型参数与Checkpoint不一致"
    assert saved.get("role") in ("full_train", "cv_selected"), "需要Full正式Checkpoint"
    train = member_frame(cfg["data"]["train"])
    assert saved["fit_member_ids"] == train.member_id.tolist(), "Checkpoint不是当前Train成员的Full模型"
    model = Model(**cfg["model"])
    model.load_state_dict(saved["model_state_dict"], strict=True)
    assert sum(p.numel() for p in model.parameters()) == 73543
    return model.to(cfg["device"]).eval(), saved


def create_run(cfg, action):
    base = Path(cfg["output_dir"]).resolve()
    allowed = (PIPE_DIR / "outputs").resolve()
    assert base.is_relative_to(allowed), "Runtime outputs must remain under outputs/."
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = base
    run = folder / f"Adaptive_seed{cfg['seed']}_{stamp}_{uuid4().hex[:6]}_{action}"
        
    run.mkdir(parents=True, exist_ok=False)
    # Save the editable source and the actual resolved settings, without manifests.
    source = (PIPE_DIR / "src/classification/settings.py").read_text(encoding="utf-8")
    def plain(value):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {k: plain(v) for k, v in value.items()}
        return value
    with (run / "config_used.py").open("w", encoding="utf-8") as stream:
        stream.write(source + "\n# 本次实际运行参数（包括Smoke覆盖）\nCONFIG = " + pformat(plain(cfg), sort_dicts=False) + "\n")
    shutil.copy2(PIPE_DIR / "src/classification/model.py", run / "model.py")
    return run


def log(run, text):
    print(text, flush=True)
    with (run / "train.log").open("a", encoding="utf-8") as stream:
        stream.write(text + "\n")
