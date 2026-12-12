"""修改config.py后直接运行；同一Full权重评价固定Test分区。"""
from src.classification import settings as config
from src.classification.util.data import load_dataset
from src.classification.util.train_utils import setup_seed, load_model, evaluate, prediction_frame, create_run, save_csv


def main(cfg=None):
    cfg = config.settings() if cfg is None else cfg
    setup_seed(cfg["seed"], cfg["cpu_threads"])
    model, checkpoint = load_model(cfg)
    partitions = [cfg["test_partition"]] if cfg["test_partition"] else list(cfg["data"]["tests"])
    assert all(p in cfg["data"]["tests"] for p in partitions)
    run = create_run(cfg, "test")
    for part in partitions:
        data = load_dataset(cfg, part)
        probabilities, metrics = evaluate(model, data, cfg)
        save_csv(run / f"{part.lower()}_predictions.csv",
                 prediction_frame(data, probabilities, cfg, seed=cfg["seed"], epoch=checkpoint["epoch"]))
        save_csv(run / f"{part.lower()}_metrics.csv", [dict(Partition=part, N=len(data), **metrics)])
        print(part, " ".join(f"{m}={metrics[m]:.6f}" for m in ["ACC", "SN", "SP", "AUC", "MCC", "F1"]))
    print(run)
    return run


if __name__ == "__main__":
    main()
