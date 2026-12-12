"""先修改本文件，再直接运行train.py、test.py、predict.py或extract_features.py。"""
from pathlib import Path

PIPE_DIR = Path(__file__).resolve().parents[2]
PROJECT_DIR = PIPE_DIR

# 当前实验。Test1/Test2共享HemoPI2_2025的Train1540和同一个Full模型。
from configs import config as user
DATASET = user.DATASET
# DATASET = "Combined7179_clean"
SEED = 42
RUN_MODE = "all"                # train.py: "cv" / "full" / "all"
DEVICE = user.DEVICE                  # 正式CPU回放；新训练可显式改为"cuda"
CPU_THREADS = 2
N_FOLDS = 5
BATCH_SIZE = 32
EVAL_BATCH_SIZE = 64
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
EPOCHS = 100
PATIENCE = 10
OPTIMIZER = "AdamW"
SCHEDULER = None                 # 冻结正式合同没有Scheduler
DROPOUT = 0.2
THRESHOLD = 0.5
# SelectionScore=.30*AUC+.30*((MCC+1)/2)+.20*ACC+.20*SN
# 严格改善才更新最佳轮，平分保留早轮；Full取五个Inner最佳轮的整数中位数。

OUTPUT_DIR = PIPE_DIR / "outputs/classification"
CHECKPOINT_PATH = None
CV_RUN_PATH = None               # RUN_MODE="full"时填已完成CV的新Run目录
TEST_PARTITION = None            # None: 所有Test；可单独填"Test1"或"Test2"

PREDICT_INPUT = user.PREDICT_INPUT             # 新序列FASTA，或含sequence和可选member_id的CSV
PREDICT_ESM_CACHE = user.PREDICT_ESM_CACHE         # 已有本入口生成的NPZ；None则实际提取ESM2并保存
PREDICT_SS3_JSON = user.PREDICT_SS3_JSON          # 可选NetSurfP C/H/E；None使用正式结构缺失回退
FEATURE_BATCH_SIZE = 8
ESM_MODEL_DIR = user.ESM_MODEL

DATASETS = {'Combined7179_clean': {'train': 'data/Combined7179_clean/Train.csv', 'tests': {'Test': 'data/Combined7179_clean/Test.csv'}, 'splits': 'data/Combined7179_clean/splits.json', 'loader': 'mmap_pool', 'features': {'member_map': 'data/features/esm2/reference_pool/members.csv', 'available': 'data/features/structure/reference_pool/available.npy', 'esm_values': 'data/features/esm2/reference_pool/esm_values.npy', 'offsets': 'data/features/esm2/reference_pool/offsets.npy', 'structure_valid': 'data/features/structure/reference_pool/structure_valid.npy', 'structure_values': 'data/features/structure/reference_pool/structure_values.npy'}, 'checkpoints': {42: 'model/combined_classifier.pt'}}, 'HemoPI1': {'train': 'data/HemoPI1/Train.csv', 'tests': {'Test': 'data/HemoPI1/Test.csv'}, 'splits': 'data/HemoPI1/splits.json', 'loader': 'packed_npz', 'features': {'member_map': 'data/features/esm2/HemoPI1/members.csv', 'esm': 'data/features/esm2/HemoPI1/esm.npz', 'structure': 'data/features/structure/HemoPI1/structure.npz'}, 'checkpoints': {}}, 'HemoPI2_2025': {'train': 'data/HemoPI2_2025/Train.csv', 'tests': {'Test1': 'data/HemoPI2_2025/Test1.csv', 'Test2': 'data/HemoPI2_2025/Test2.csv'}, 'splits': 'data/HemoPI2_2025/splits.json', 'loader': 'split_npz', 'features': {'Train': {'layer_2': 'data/features/esm2/HemoPI2_2025/Train/layer_2.npz', 'layer_4': 'data/features/esm2/HemoPI2_2025/Train/layer_4.npz', 'layer_6': 'data/features/esm2/HemoPI2_2025/Train/layer_6.npz', 'structure': 'data/features/structure/HemoPI2_2025/Train/nsp_residues.npz'}, 'Test1': {'layer_2': 'data/features/esm2/HemoPI2_2025/Test1/layer_2.npz', 'layer_4': 'data/features/esm2/HemoPI2_2025/Test1/layer_4.npz', 'layer_6': 'data/features/esm2/HemoPI2_2025/Test1/layer_6.npz', 'structure': 'data/features/structure/HemoPI2_2025/Test1/nsp_residues.npz'}, 'Test2': {'layer_2': 'data/features/esm2/HemoPI2_2025/Test2/layer_2.npz', 'layer_4': 'data/features/esm2/HemoPI2_2025/Test2/layer_4.npz', 'layer_6': 'data/features/esm2/HemoPI2_2025/Test2/layer_6.npz', 'structure': 'data/features/structure/HemoPI2_2025/Test2/nsp_residues.npz'}}, 'checkpoints': {42: 'model/hemopi2_classifier.pt'}}, 'HemoPI2_classic': {'train': 'data/HemoPI2_classic/Train.csv', 'tests': {'Test': 'data/HemoPI2_classic/Test.csv'}, 'splits': 'data/HemoPI2_classic/splits.json', 'loader': 'packed_npz', 'features': {'member_map': 'data/features/esm2/HemoPI2_classic/members.csv', 'esm': 'data/features/esm2/HemoPI2_classic/esm_l246.npz', 'structure': 'data/features/structure/HemoPI2_classic/structure.npz'}, 'checkpoints': {}}, 'HemoPI3_clean': {'train': 'data/HemoPI3_clean/Train.csv', 'tests': {'Test': 'data/HemoPI3_clean/Test.csv'}, 'splits': 'data/HemoPI3_clean/splits.json', 'loader': 'mmap_pool', 'features': {'member_map': 'data/features/esm2/reference_pool/members.csv', 'available': 'data/features/structure/reference_pool/available.npy', 'esm_values': 'data/features/esm2/reference_pool/esm_values.npy', 'offsets': 'data/features/esm2/reference_pool/offsets.npy', 'structure_valid': 'data/features/structure/reference_pool/structure_valid.npy', 'structure_values': 'data/features/structure/reference_pool/structure_values.npy'}, 'checkpoints': {}}, 'HLPpredFuse': {'train': 'data/HLPpredFuse/Train.csv', 'tests': {'Test': 'data/HLPpredFuse/Test.csv'}, 'splits': 'data/HLPpredFuse/splits.json', 'loader': 'packed_npz', 'features': {'member_map': 'data/features/esm2/HLPpredFuse/members.csv', 'esm': 'data/features/esm2/HLPpredFuse/esm.npz', 'structure': 'data/features/structure/HLPpredFuse/structure.npz'}, 'checkpoints': {}}, 'RNNHem_deduplicated': {'train': 'data/RNNHem_deduplicated/Train.csv', 'tests': {'Test': 'data/RNNHem_deduplicated/Test.csv'}, 'splits': 'data/RNNHem_deduplicated/splits.json', 'loader': 'packed_npz', 'features': {'member_map': 'data/features/esm2/RNNHem_deduplicated/members.csv', 'esm': 'data/features/esm2/RNNHem_deduplicated/esm.npz', 'structure': 'data/features/structure/RNNHem_deduplicated/structure.npz'}, 'checkpoints': {}}}

def feature_binding(name, data):
    from copy import deepcopy
    data = deepcopy(data)
    root = Path(user.FEATURE_DIR).expanduser().resolve()
    if (root / 'esm2').is_dir():
        # Existing original cache layout; source caches remain outside this repository.
        def relocate(value):
            if isinstance(value, dict): return {k: relocate(v) for k,v in value.items()}
            if isinstance(value, str) and value.startswith('data/features/'):
                return str(root / value[len('data/features/'):])
            return value
        data['features'] = relocate(data['features'])
    else:
        data['loader'] = 'split_npz'
        data['features'] = {}
        for part in ['Train', *data['tests']]:
            folder = root / name / part
            data['features'][part] = {**{f'layer_{k}': str(folder/f'layer_{k}.npz') for k in (2,4,6)},
                                      'structure': str(folder/'nsp_residues.npz')}
    return data

DATASETS = {name: feature_binding(name, data) for name,data in DATASETS.items()}


def settings():
    """将本文件的参数交给脚本，不读取CLI或多层配置。"""
    assert DATASET in DATASETS, f"未知Dataset: {DATASET}"
    assert N_FOLDS == 5 and OPTIMIZER == "AdamW" and SCHEDULER is None
    assert THRESHOLD == 0.5, "正式Adaptive采用概率>=0.5"
    cfg = dict(dataset=DATASET, seed=SEED, run_mode=RUN_MODE, device=DEVICE, cpu_threads=CPU_THREADS,
                n_folds=N_FOLDS, batch_size=BATCH_SIZE, eval_batch_size=EVAL_BATCH_SIZE,
                learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY, max_epochs=EPOCHS,
                patience=PATIENCE, optimizer=OPTIMIZER, scheduler=SCHEDULER, threshold=THRESHOLD,
                model=dict(projection_dim=128, hidden_dim=64, dropout=DROPOUT),
                full_extra_epochs=10 if DATASET == "HemoPI2_2025" else 0,
                data=DATASETS[DATASET], output_dir=OUTPUT_DIR, cv_run_path=CV_RUN_PATH,
                checkpoint=CHECKPOINT_PATH or DATASETS[DATASET]["checkpoints"].get(SEED),
                test_partition=TEST_PARTITION, predict_input=PREDICT_INPUT,
                predict_esm_cache=PREDICT_ESM_CACHE, predict_ss3_json=PREDICT_SS3_JSON,
                feature_batch_size=FEATURE_BATCH_SIZE, esm_model_dir=ESM_MODEL_DIR)

    value = cfg["checkpoint"]
    if value is not None and not Path(value).is_absolute():
        cfg["checkpoint"] = PIPE_DIR / value
    return cfg
