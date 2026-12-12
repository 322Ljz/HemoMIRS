"""直接运行；在config.py选择Dataset、Seed及cv/full/all。"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.classification import settings as config
from src.classification.model import Model
from src.classification.util.data import load_dataset, load_splits, make_loader, data_path
from src.classification.util.metrics import calculate_metrics, selection_score
from src.classification.util.train_utils import (setup_seed, optimizer_for, train_epoch, evaluate, prediction_frame,
                              save_csv, save_checkpoint, create_run, log)


def cross_validate(dataset, cfg, run):
    splits = load_splits(data_path(cfg["data"]["splits"]), dataset.meta.label)
    (run / "checkpoints").mkdir()
    oof, assignments, folds = np.full(len(dataset), np.nan), np.zeros(len(dataset), dtype=int), []
    for fold in range(1, cfg["n_folds"] + 1):
        split = splits[str(fold)]
        setup_seed(cfg["seed"], cfg["cpu_threads"])
        model = Model(**cfg["model"]).to(cfg["device"])
        optimizer = optimizer_for(model, cfg)
        best_score, best_epoch, stale, inner = -float("inf"), 0, 0, []
        # Inner仅选轮；不能把这个模型直接拿去评价Outer holdout。
        for epoch in range(1, cfg["max_epochs"] + 1):
            batches = make_loader(dataset, split["inner_fit"], cfg["batch_size"], True, cfg["seed"] + epoch)
            loss = train_epoch(model, batches, optimizer, cfg["device"])
            _, metrics = evaluate(model, dataset, cfg, split["inner_validation"])
            score = selection_score(metrics)
            if score > best_score:
                best_score, best_epoch, stale = score, epoch, 0
            else:
                stale += 1
            inner.append(dict(epoch=epoch, train_loss=loss, SelectionScore=score, best_epoch=best_epoch, **metrics))
            log(run, f"Fold {fold} Inner epoch {epoch}: score={score:.6f}, best epoch={best_epoch}")
            if stale >= cfg["patience"]:
                break
        save_csv(run / f"fold_{fold:02d}_inner.csv", inner)

        # 从同Seed重新初始化，在Outer Train拟合选定轮数。
        setup_seed(cfg["seed"], cfg["cpu_threads"])
        model = Model(**cfg["model"]).to(cfg["device"])
        optimizer = optimizer_for(model, cfg)
        for epoch in range(1, best_epoch + 1):
            batches = make_loader(dataset, split["outer_train"], cfg["batch_size"], True, cfg["seed"] + epoch)
            loss = train_epoch(model, batches, optimizer, cfg["device"])
            log(run, f"Fold {fold} Outer refit {epoch}/{best_epoch}: loss={loss:.6f}")
        save_checkpoint(run / "checkpoints" / f"fold_{fold:02d}_outer.pt", model, optimizer, best_epoch,
                        cfg, dataset.meta.iloc[split["outer_train"]].member_id, role="outer_refit", fold=fold)
        probability, metrics = evaluate(model, dataset, cfg, split["outer_holdout"])
        held = split["outer_holdout"]
        assert (assignments[held] == 0).all()
        oof[held], assignments[held] = probability, fold
        folds.append(dict(fold=fold, selected_epoch=best_epoch, inner_stop_epoch=len(inner), **metrics))
        save_csv(run / f"fold_{fold:02d}_predictions.csv",
                 prediction_frame(dataset, probability, cfg, held, fold=fold))
    assert np.isfinite(oof).all() and (assignments > 0).all()
    fold_frame = pd.DataFrame(folds)
    save_csv(run / "cv_metrics.csv", fold_frame)
    save_csv(run / "oof_predictions.csv", prediction_frame(dataset, oof, cfg, fold=assignments))
    metrics = list(calculate_metrics(dataset.meta.label, oof))[:8]
    summary = [dict(Scope="CV_mean", **fold_frame[metrics].mean()),
               dict(Scope="CV_FoldSD", **fold_frame[metrics].std(ddof=1)),
               dict(Scope="OOF", **calculate_metrics(dataset.meta.label, oof, cfg["threshold"]))]
    save_csv(run / "cv_summary.csv", summary)
    return int(np.median(fold_frame.selected_epoch))


def selected_full_epoch(dataset, cfg):
    assert cfg["cv_run_path"], 'RUN_MODE="full"需要CV_RUN_PATH，不能跳过Train内部选轮'
    prior = Path(cfg["cv_run_path"])
    folds = pd.read_csv(prior / "cv_metrics.csv")
    oof = pd.read_csv(prior / "oof_predictions.csv")
    assert len(folds) == 5 and set(folds.fold) == set(range(1, 6))
    assert oof.member_id.tolist() == dataset.meta.member_id.tolist()
    assert (folds.selected_epoch > 0).all() and (folds.selected_epoch <= cfg["max_epochs"]).all()
    assert (folds.selected_epoch == np.floor(folds.selected_epoch)).all()
    saved = torch.load(prior / "checkpoints/fold_01_outer.pt", map_location="cpu", weights_only=False)
    keys = ["dataset", "seed", "model", "batch_size", "eval_batch_size", "learning_rate", "weight_decay",
            "max_epochs", "patience", "optimizer", "scheduler", "threshold", "device", "cpu_threads", "data"]
    assert all(saved["config"][key] == cfg[key] for key in keys), "CV与Full的数据或训练参数不一致"
    assert (prior / "model.py").read_bytes() == (config.PIPE_DIR / "src/classification/model.py").read_bytes(), "CV后模型源码已变更"
    return int(np.median(folds.selected_epoch))


def full_training(dataset, cfg, run, selected_epoch):
    setup_seed(cfg["seed"], cfg["cpu_threads"])
    model = Model(**cfg["model"]).to(cfg["device"])
    optimizer = optimizer_for(model, cfg)
    total = selected_epoch + cfg["full_extra_epochs"]
    rows = []
    for epoch in range(1, total + 1):
        batches = make_loader(dataset, batch_size=cfg["batch_size"], shuffle=True, seed=cfg["seed"] + epoch)
        update_loss = train_epoch(model, batches, optimizer, cfg["device"])
        devices = [torch.device(cfg["device"]).index or 0] if cfg["device"].startswith("cuda") else []
        with torch.random.fork_rng(devices=devices):
            _, metrics = evaluate(model, dataset, cfg)
        rows.append(dict(epoch=epoch, update_loss=update_loss, **metrics))
        log(run, f"Full epoch {epoch}/{total}: loss={update_loss:.6f}")
        if epoch == selected_epoch:
            save_checkpoint(run / "full_checkpoint.pt", model, optimizer, epoch, cfg, dataset.meta.member_id,
                            role="cv_selected" if cfg["dataset"] == "HemoPI2_2025" else "full_train", E_CV=selected_epoch)
    if cfg["full_extra_epochs"]:
        save_checkpoint(run / "extended_last.pt", model, optimizer, total, cfg, dataset.meta.member_id,
                        role="extended_last", E_CV=selected_epoch)
    save_csv(run / "full_epoch_metrics.csv", rows)
    return run / "full_checkpoint.pt"


def main(cfg=None):
    cfg = config.settings() if cfg is None else cfg
    assert cfg["run_mode"] in {"cv", "full", "all"}
    setup_seed(cfg["seed"], cfg["cpu_threads"])
    dataset = load_dataset(cfg, "Train")
    epoch = selected_full_epoch(dataset, cfg) if cfg["run_mode"] == "full" else None
    run = create_run(cfg, cfg["run_mode"])
    if cfg["run_mode"] != "full":
        epoch = cross_validate(dataset, cfg, run)
    if cfg["run_mode"] != "cv":
        full_training(dataset, cfg, run, epoch)
    log(run, f"COMPLETE: selected Full epoch={epoch}; output={run}")
    return run


if __name__ == "__main__":
    main()
