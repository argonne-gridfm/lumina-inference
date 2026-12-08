<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/lumina-horizontal-dark.svg">
    <img alt="LUMINA" src="docs/assets/brand/lumina-horizontal-light.svg" height="64">
  </picture>
</p>

# ⚡ lumina-inference

Lightweight inference package for **LUMINA** trained models. Load models from Hugging Face and run predictions.

```mermaid
flowchart LR
    A["🔧 Initialize<br/><b>Device + Modeler</b>"] --> B["📦 Load Artifacts<br/>+ Build Model<br/><b>Artifacts → OPFHeteroGNN</b>"]
    B --> C{"Data Ingestion<br/>Pathway"}
    C -->|Pathway A| D["📊 Batch Pipeline<br/><b>OPFDataset → DataLoader → Batch</b>"]
    C -->|Pathway B| E["🎯 Single-Sample Ingestion<br/><b>load_from_* → HeteroData</b>"]
    D --> F["⚡ Forward Pass<br/>+ Collect Outputs<br/><b>Predictions</b>"]
    E --> F

    style A fill:#4a90e2,color:#fff
    style B fill:#4a90e2,color:#fff
    style C fill:#f5a623,color:#fff
    style D fill:#7ed321,color:#fff
    style E fill:#bd10e0,color:#fff
    style F fill:#4a90e2,color:#fff
```

## 📦 Installation

Install from source:

```bash
git clone https://github.com/argonne-gridfm/lumina-inference.git
cd lumina-inference
pip install -e .
```

### Prerequisites

- 🐍 Python ≥ 3.9
- 🔥 PyTorch ≥ 2.0
- 🔗 PyTorch Geometric ≥ 2.4

## 🚀 Quick Start

### 🔌 Standard OPF Dataset Pipeline

```python
import json
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from lumina_inference.modeler import Modeler
from lumina_inference.dataset.opf_dataset import OPFDataset
from lumina_inference.loader.opf_loader import DataLoader

# Download model artifacts from Hugging Face
config_path = hf_hub_download(repo_id="argonne/LUMINA", filename="config.json")
safetensors_path = hf_hub_download(repo_id="argonne/LUMINA", filename="model.safetensors")

# Load config
with open(config_path, "r") as f:
    config_data = json.load(f)

# Set up device and modeler. Name the case being served: a checkpoint that
# carries demand statistics for several cases cannot guess which to apply.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
case_name = config_data.get("case_name", "pglib_opf_case14_ieee")
modeler = Modeler(device, case_name=case_name)

# Load model
state_dict = load_file(safetensors_path)
modeler.load_model(config_data, state_dict)

# Load dataset and create loader. virtual_node_transform is None for a plain
# checkpoint and the per-sample graph augmentation for a virtual-node one,
# which has to be applied before the loader collates.
dataset = OPFDataset(
    root="./opf_data",
    case_name=case_name,
    transform=modeler.virtual_node_transform,
)
loader = DataLoader(dataset, batch_size=1, shuffle=False)

# Run predictions
preds = modeler.run_predictions(loader, max_batches=50)
print(f"Collected predictions for {len(preds)} batches.")
```

### ✨ Flexible Ingestion (New)

Load data from Python dicts, JSON strings, JSON files, or MATPOWER `.m` files — no `OPFDataset` pipeline required:

```python
from lumina_inference import load_from_dict, load_from_json_file, load_from_matpower

# From a Python dict (no ground-truth solution needed)
data = load_from_dict(opf_dict)

# From a JSON file
data = load_from_json_file("path/to/case.json", require_solution=False)

# From a MATPOWER .m file (requires pandapower)
data = load_from_matpower("path/to/case14.m")

# Single-sample prediction (no DataLoader needed)
predictions = modeler.predict_single(data)
print(predictions["bus"].shape)       # [n_bus, 2]  — va, vm
print(predictions["generator"].shape) # [n_gen, 2]  — pg, qg
```

### 🧬 Generic Heterogeneous Graphs

Build arbitrary `HeteroData` objects for non-OPF use cases:

```python
import torch
from lumina_inference import build_hetero_data

data = build_hetero_data(
    nodes={
        "protein": {"x": torch.randn(100, 64)},
        "drug":    {"x": torch.randn(50, 32)},
    },
    edges={
        ("protein", "interacts", "drug"): {
            "edge_index": torch.randint(0, 50, (2, 200)),
        },
    },
)
```

> 📖 See [examples/flexible_ingestion.py](examples/flexible_ingestion.py) for runnable examples.

## 🗂️ Model Artifacts

This package expects two files from the Hugging Face model repository:

| File | Description |
|---|---|
| `config.json` | Model architecture configuration (metadata, input channels, hidden channels, etc.), plus `minmax_scaling`, and for a virtual-node checkpoint the `virtual_node` block and `case_name` |
| `model.safetensors` | Model weights in SafeTensors format |

These are downloaded automatically via `huggingface_hub.hf_hub_download()`.

## 📐 Input Data Format

The package uses the **OPFData** heterogeneous graph format with the following node and edge types:

### 🟢 Node Types
- **`bus`**: Power system buses. Raw input shape `[num_buses, 4]` with columns `[base_kv, bus_type, vmin, vmax]`, where `bus_type` is 1-indexed (`1=PQ`, `2=PV`, `3=ref`, `4=isolated`; integer-valued floats such as `1.0` are accepted, and invalid values raise `SchemaValidationError`); `process_opf_dict()` one-hot encodes `bus_type` into `[base_kv, vmin, vmax, pq, pv, ref, isolated]` (7 features)
- **`generator`**: Generators with features `[mbase, pg, pmin, pmax, qg, qmin, qmax, vg, costs...]` (11 features)
- **`load`**: Loads with features `[pd, qd]` (2 features)
- **`shunt`**: Shunts with features `[bs, gs]` (2 features)

### 🔗 Edge Types
- **`('bus', 'ac_line', 'bus')`**: AC transmission lines with impedance/rating attributes
- **`('bus', 'transformer', 'bus')`**: Transformers with tap/shift attributes
- **`('generator', 'generator_link', 'bus')`**: Generator-to-bus connections
- **`('load', 'load_link', 'bus')`**: Load-to-bus connections
- **`('shunt', 'shunt_link', 'bus')`**: Shunt-to-bus connections

### 📤 Output Format

Predictions are returned as a dictionary mapping node types to tensors:
- `predictions['bus']`: Tensor of shape `[n_bus, 2]` — voltage angle (va) and voltage magnitude (vm)
- `predictions['generator']`: Tensor of shape `[n_gen, 2]` — active power (pg) and reactive power (qg)

## 🐳 Docker

Build and run with Docker:

```bash
# Build CPU image
docker build -t lumina-inference .

# Run tests
docker run --rm lumina-inference pytest tests/test_flexible_ingestion.py -v

# Interactive shell
docker run --rm -it lumina-inference bash
```

Or use Docker Compose:

```bash
# Run inference check
docker compose up inference

# Run test suite
docker compose up test

# GPU inference (requires NVIDIA Container Toolkit)
docker compose --profile gpu up inference-gpu
```

Build with GPU support:

```bash
docker build \
  --build-arg BASE_IMAGE=pytorch/pytorch:2.3.1-cuda12.1-cudnn9-runtime \
  -t lumina-inference:gpu .
```

## 📚 API Reference

### 🎯 `Modeler(device, *, fail_on_missing=False, verbose=True, demand_stats=None, case_name=None, virtual_node=True)`

Main class for loading models and running predictions.

**Methods:**
- `load_model(config_data, state_dict)` — Construct model from config and load weights
- `predict_batch(batch, minmax_scaling=None)` — Run forward pass on a single batch
- `predict_single(data, minmax_scaling=None, validate=True)` — Run prediction on a single `HeteroData` sample (no DataLoader needed)
- `run_predictions(loader, max_batches=None, minmax_scaling=None)` — Run predictions over a data loader

**Properties:**
- `minmax_scaling` — the setting resolved from the config at load time
- `virtual_node_transform` — the augmentation this checkpoint's graphs need, or `None`
- `demand_stats_in_use` — the demand statistics actually applied to the virtual node, or `None`

### ⚖️ Min-max scaling

Min-max scaling maps the model's raw outputs onto each bus's voltage band and
each generator's power limits with a sigmoid. Weights are trained either with
it or without it, and applying the wrong setting does not fail — it silently
squashes `vm`, `pg` and `qg` through bounds the weights never saw.

Training records its own setting, so `minmax_scaling=None` (the default on
every predict method) means **use what the checkpoint recorded**:

| `config.json` | caller passes | result |
|---|---|---|
| nothing recorded | `None` | `True`, with a warning that it was assumed |
| `minmax_scaling: false` | `None` | `False` |
| `minmax_scaling: false` | `True` | `True`, with a mismatch warning |
| anything | `True` / `False` | the caller's value |

Pass an explicit value to override; the effective default remains `True`.

### 🌐 Virtual-node checkpoints

Some checkpoints are trained on an augmented graph: one global `grid` node
wired to every other node type, plus reverse counterparts for the branch
relations. `Modeler` reconstructs that augmentation from the checkpoint's own
metadata and reads its demand statistics from the config, so serving one takes
no extra arguments — unless the config carries statistics for more than one
case, in which case name the case being served:

```python
# config.json names a single case, or carries a one-row table
modeler = Modeler(device)

# config.json carries several cases: say which one
modeler = Modeler(device, case_name="pglib_opf_case14_ieee")

modeler.load_model(config_data, state_dict)
predictions = modeler.predict_single(load_from_json_file("case.json"))
```

A multi-case checkpoint loaded without a `case_name` raises on load, listing
the cases it knows, rather than quietly applying the wrong network's scale.

Batches are collated before prediction while the virtual node has to be added
per sample, so for the dataset pipeline pass the transform to the dataset:

```python
dataset = OPFDataset(root, case_name, transform=modeler.virtual_node_transform)
```

#### Demand statistics

A width-4 `grid` node standardises total demand against a mean and standard
deviation. Those describe a pool of samples rather than any single graph, so
they cannot be recovered from the input and `config.json` records them per case:

```json
"virtual_node": {
  "enabled": true,
  "variant": "allnode_demand",
  "demand_stats": {
    "pglib_opf_case14_ieee": [[p_mean, p_std], [q_mean, q_std]]
  }
}
```

Total demand scales with the network, so the row has to be chosen by name:

| config.json | constructor | result |
|---|---|---|
| table + `case_name` | nothing | that case's row |
| one-case table | nothing | the only row |
| many-case table | nothing | raises, listing the cases |
| many-case table | `case_name="…"` | that case's row |
| anything | `demand_stats=((pm, ps), (qm, qs))` | used as-is, no lookup |
| anything | `demand_stats={case: [[…], […]]}` | merged over the config's rows |
| no table | nothing | raises — pass `demand_stats` |

A checkpoint whose config carries no table raises on load rather than silently
zeroing those channels, which would leave the virtual node without the demand
signal the weights read. To supply or substitute your own, build a table with
`compute_demand_stats(samples)` over a pool of samples for the case.
`demand_stats_in_use` reports what was applied, and `virtual_node=False` skips
detection entirely.

### 🧮 Model configuration keys

The whole `config["models"]["HGT"]` (or `config["models"]["EHGT"]`) block reaches the model constructor, so
architecture keys recorded at training time apply automatically — including
`use_demand_sum_rule`, which ties each graph's total active generation to its
demand plus estimated series losses instead of letting each generator pick a
setpoint alone (defaults to off). For `EHGT` checkpoints, `edge_dim_dict`,
`edge_attr_norm`, and `edge_attr_scale` control how transmission branch
attributes (`edge_attr`) are encoded into attention keys and values.

### 📥 Ingestion Functions

| Function | Description |
|---|---|
| `load_from_dict(data_dict, require_solution=False)` | Convert a Python dict to `HeteroData` |
| `load_from_json_file(path, require_solution=False)` | Load from a JSON file |
| `load_from_json_string(json_str, require_solution=False)` | Parse a JSON string |
| `load_from_matpower(path)` | Load from a MATPOWER `.m` file (requires `pandapower`) |
| `process_opf_dict(obj, require_solution=False)` | Core OPF dict → `HeteroData` converter |
| `build_hetero_data(nodes, edges, graph_attrs=None)` | Build generic `HeteroData` from dicts |

### 🌐 Virtual-node helpers

| Function / Class | Description |
|---|---|
| `variant_from_metadata(metadata, demand_stats=None)` | Reconstruct a checkpoint's augmentation from its metadata, or `None` if it has none |
| `make_variant(name, demand_stats=None)` | Build a named variant (`legacy`, `allnode_ones`, `allnode_demand`) |
| `compute_demand_stats(samples)` | `((pd_mean, pd_std), (qd_mean, qd_std))` over a sample pool |
| `select_demand_stats(table, case_name=None)` | Pick one case's row out of a per-case table |
| `needs_demand_stats(metadata)` | Whether a checkpoint declares a demand-carrying virtual node |
| `extend_metadata(metadata, variant)` | Add the variant's node and relations to a metadata dict |
| `AddHeteroVirtualNode`, `AddReverseGridEdges` | The underlying PyG transforms |

### 🛡️ Validation

| Function / Class | Description |
|---|---|
| `detect_schema(data)` | Returns `"opf"` or `"generic"` based on node types |
| `validate_hetero_data(data, model_metadata, model_input_channels)` | Validate data against model expectations |
| `validate_opf_schema(data)` | Validate OPF-specific schema and feature dimensions |
| `SchemaValidationError` | Raised when schema doesn't match expectations |
| `FeatureDimensionError` | Raised when feature dimensions are wrong |
| `MissingDataError` | Raised when required data is missing |

### 📊 `OPFDataset(root, case_name, group_id=0, ...)`

Dataset class for loading OPF data from the GridOpt dataset.

### 🔄 `DataLoader(dataset, batch_size=1, shuffle=False, ...)`

Data loader with heterogeneous graph batching support.

## 🗺️ Supported Cases

| Case Name | Buses |
|---|---|
| `pglib_opf_case14_ieee` | 14 |
| `pglib_opf_case30_ieee` | 30 |
| `pglib_opf_case57_ieee` | 57 |
| `pglib_opf_case118_ieee` | 118 |
| `pglib_opf_case500_goc` | 500 |
| `pglib_opf_case2000_goc` | 2,000 |
| `pglib_opf_case4661_sdet` | 4,661 |
| `pglib_opf_case6470_rte` | 6,470 |
| `pglib_opf_case10000_goc` | 10,000 |
| `pglib_opf_case13659_pegase` | 13,659 |

## 📄 License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for details.

Copyright 2026 UChicago Argonne, LLC.
