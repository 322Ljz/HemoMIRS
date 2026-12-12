# HemoMIRS

HemoMIRS is a framework for hemolytic peptide classification using frozen multilayer ESM2 representations, channel/residue refinement, SS3-assisted local encoding and peptide-level evidence pooling. The HC50 regression network is trained independently with a scalar output.

## Repository structure
```
configs/config.py                 editable task, dataset, device and external paths
data/                             prepared sequence datasets and fixed partitions
model/                            three pretrained task models
src/classification/               classification implementation
src/regression/                   independent regression implementation
examples/hemopi2_test_predictions.csv
prepare_features.py               local feature preparation
train.py                          model training
test.py                           fixed-test evaluation
predict.py                        sequence prediction
requirements.txt
```

## Installation
Python 3.10 is recommended.
```
pip install -r requirements.txt
```

## Configuration and execution
Edit configs/config.py, then run the required entry point directly:
```
python prepare_features.py
python train.py
python test.py
python predict.py
```
No additional command-line options are required. TASK is classification or regression. DATASET defaults to HemoPI2_2025; regression supports this dataset only. Combined7179_clean also has a pretrained classifier. The other prepared protocols support new training but do not include pretrained task weights. Training occurs only when train.py is explicitly run. Generated files are written under outputs/ and are excluded from version control.

The supplied checkpoints are combined_classifier.pt, hemopi2_classifier.pt and hemopi2_regressor.pt. They fit the complete training partitions of 4672, 1540 and 1540 sequences, respectively. Held-out test members are not used for fitting.

## Local feature preparation
Residue features, NetSurfP exports and ESM2 encoder weights are not distributed. Set FEATURE_DIR to a directory on your machine:

- To reuse existing caches, point to their root containing esm2/ and structure/.
- For new extraction, choose a new directory and run prepare_features.py. It writes <protocol>/<partition>/layer_2.npz, layer_4.npz, layer_6.npz and nsp_residues.npz, with member identity and residue alignment checks.

ESM_MODEL defaults to facebook/esm2_t6_8M_UR50D. Transformers retrieves the encoder into its local cache when extraction is requested. An external local Hugging Face model directory can be supplied instead. The encoder is frozen; layers 2/4/6 each provide 320-dimensional residue representations. BOS/EOS are removed without truncating the peptide.

Run NetSurfP separately. prepare_features.py first exports member-ID FASTA files to FEATURE_DIR/inputs/<protocol>/. Supply aligned predicted SS3 probabilities in SS3_INPUT_DIR/<protocol>/<partition>.csv. Required columns are member_id, position (1-based), SS3_C, SS3_H and SS3_E; residue is optional for an additional sequence check. Convert the external tool's column names to this schema. Alternatively supply <partition>.json with sequence and per-residue probabilities in C/H/E order. Use probabilities rather than hard labels, then rerun prepare_features.py. Only the used SS3 channels are populated in the canonical17 container.

Complete SS3 is required by default. ALLOW_MISSING_STRUCTURE=True explicitly enables the original missing-structure fallback, which is a different input condition. Features must be prepared before training or fixed-test evaluation. No online NetSurfP submission is performed by the code.

## Prediction
With PREDICT_INPUT=None, predict.py runs the prepared test example: HemoPI2 Test1 for classification/regression, or Combined Test for classification. test.py evaluates both HemoPI2 classification test partitions. For new peptides, assign a FASTA/CSV path to PREDICT_INPUT; CSV requires sequence and may include member_id. PREDICT_ESM_CACHE optionally reuses aligned query features, and PREDICT_SS3_JSON supplies query SS3. The same explicit structure-availability rule applies to queries.

Classification returns positive-class softmax probability, with label 1 denoting hemolytic peptides and a threshold of 0.5. Regression returns pHC50=-log10(HC50/μM), with HC50=10**(-pHC50) μM. Extended independent test set is used for classification only.

examples/hemopi2_test_predictions.csv is a single per-sequence output example with member_id, sequence, true_label, positive_probability and predicted_class columns.

## Data partitions
| Protocol | Training | Test |
|---|---:|---:|
| HemoPI1 | 884 | 220 |
| HemoPI2_classic | 812 | 202 |
| HemoPI3_clean | 1296 | 325 |
| RNNHem_deduplicated | 1849 | 463 |
| HLPpredFuse | 2815 | 703 |
| Combined7179_clean | 4672 | 1169 |
| HemoPI2_2025 | 1540 | HemoPI2 test set:386; Extended independent test set:987 |

The seven partition JSON files preserve fixed memberships. Input and checkpoint paths are resolved from the repository location; external feature/model paths are configured by the user. Confirm upstream data redistribution permissions and the repository license before publication.
