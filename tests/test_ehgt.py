"""Tests for EHGTConv, EHGT model architecture, and Modeler EHGT serving.

All tests are offline and use synthetic graphs and weights.

Copyright 2026 UChicago Argonne, LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
implied. See the License for the specific language governing
permissions and limitations under the License.
"""

import json
import math

import pytest
import torch
from torch_geometric.data import Batch, HeteroData
from torch_geometric.nn import HGTConv

from lumina_inference.dataset.utils import hetero_batch_kwargs
from lumina_inference.dataset.virtual_node import extend_metadata, make_variant
from lumina_inference.model import EHGT, EHGTConv, HGT
from lumina_inference.modeler import Modeler


def _build_dummy_hetero_data(seed: int = 0) -> HeteroData:
    """Build a small OPF-shaped HeteroData sample with edge attributes."""
    gen = torch.Generator().manual_seed(seed)
    data = HeteroData()

    bus_x = torch.randn(10, 7, generator=gen)
    bus_x[:, 1] = 0.9
    bus_x[:, 2] = 1.1
    data["bus"].x = bus_x

    gen_x = torch.randn(4, 11, generator=gen)
    gen_x[:, 2] = 0.0
    gen_x[:, 3] = 2.0
    gen_x[:, 5] = -1.0
    gen_x[:, 6] = 1.0
    data["generator"].x = gen_x

    data["load"].x = torch.rand(6, 2, generator=gen) * 0.3 + 0.2
    data["shunt"].x = torch.randn(2, 2, generator=gen)

    data["bus", "ac_line", "bus"].edge_index = torch.tensor(
        [[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long
    )
    data["bus", "ac_line", "bus"].edge_attr = (
        torch.rand(4, 9, generator=gen) * 0.2 + 0.01
    )

    data["bus", "transformer", "bus"].edge_index = torch.tensor(
        [[1, 3], [3, 1]], dtype=torch.long
    )
    xf_attr = torch.rand(2, 11, generator=gen) * 0.2 + 0.01
    xf_attr[:, 7] = 1.0
    data["bus", "transformer", "bus"].edge_attr = xf_attr

    data["generator", "generator_link", "bus"].edge_index = torch.tensor(
        [[0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.long
    )
    data["bus", "generator_link", "generator"].edge_index = torch.tensor(
        [[0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.long
    )

    data["load", "load_link", "bus"].edge_index = torch.tensor(
        [[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5]], dtype=torch.long
    )
    data["bus", "load_link", "load"].edge_index = torch.tensor(
        [[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5]], dtype=torch.long
    )

    data["shunt", "shunt_link", "bus"].edge_index = torch.tensor(
        [[0, 1], [0, 1]], dtype=torch.long
    )
    data["bus", "shunt_link", "shunt"].edge_index = torch.tensor(
        [[0, 1], [0, 1]], dtype=torch.long
    )

    return data


def _extract_edge_attr_dict(data: HeteroData):
    return {
        et: data[et].edge_attr
        for et in data.edge_types
        if getattr(data[et], "edge_attr", None) is not None
    }


def test_ehgt_conv_zero_init_equivalence_with_hgt():
    """Verify zero-init EHGTConv matches PyG HGTConv numerically."""
    data = _build_dummy_hetero_data()
    metadata = (data.node_types, data.edge_types)
    in_channels = {nt: data[nt].x.size(1) for nt in data.node_types}
    edge_dim_dict = {
        ("bus", "ac_line", "bus"): 9,
        ("bus", "transformer", "bus"): 11,
    }

    torch.manual_seed(42)
    hgt_conv = HGTConv(in_channels, 32, metadata, heads=2)
    ehgt_conv = EHGTConv(
        in_channels, 32, metadata, heads=2, edge_dim_dict=edge_dim_dict
    )
    ehgt_conv.load_state_dict(hgt_conv.state_dict(), strict=False)

    edge_attr_dict = _extract_edge_attr_dict(data)
    with torch.no_grad():
        out_hgt = hgt_conv(data.x_dict, data.edge_index_dict)
        out_ehgt = ehgt_conv(
            data.x_dict, data.edge_index_dict, edge_attr_dict=edge_attr_dict
        )

    for nt in out_hgt:
        if out_hgt[nt] is not None:
            assert torch.allclose(out_hgt[nt], out_ehgt[nt], atol=1e-6)


def test_ehgt_log_scaled_zero_init_equals_hgt():
    """Verify EHGT with log_scaled matches HGT when edge weights are zero."""
    data = _build_dummy_hetero_data()
    metadata = (data.node_types, data.edge_types)
    in_channels = {nt: data[nt].x.size(1) for nt in data.node_types}
    edge_dim_dict = {
        ("bus", "ac_line", "bus"): 9,
        ("bus", "transformer", "bus"): 11,
    }

    torch.manual_seed(0)
    hgt = HGT(
        metadata=metadata,
        input_channels=in_channels,
        hidden_channels=16,
        num_layers=2,
        num_heads=2,
    ).eval()
    ehgt = EHGT(
        metadata=metadata,
        input_channels=in_channels,
        hidden_channels=16,
        num_layers=2,
        num_heads=2,
        edge_dim_dict=edge_dim_dict,
        edge_attr_norm="log_scaled",
        edge_attr_scale=2e-3,
    ).eval()

    load_res = ehgt.load_state_dict(hgt.state_dict(), strict=False)
    assert not load_res.unexpected_keys
    assert all(
        c.edge_attr_norm == "log_scaled" and c.edge_attr_scale == 2e-3
        for c in ehgt.convs
    )

    edge_attr_dict = _extract_edge_attr_dict(data)
    with torch.no_grad():
        out_h = hgt(data.x_dict, data.edge_index_dict, None, minmax_scaling=False)
        out_e = ehgt(
            data.x_dict,
            data.edge_index_dict,
            edge_attr_dict,
            minmax_scaling=False,
        )

    for nt in ("bus", "generator"):
        assert torch.allclose(out_h[nt], out_e[nt], atol=1e-6)


def test_ehgt_conv_edge_attr_norm_modes_and_batch_isolation():
    """Verify all edge_attr_norm modes and per-graph Batch normalization."""
    data = _build_dummy_hetero_data()
    data["bus", "ac_line", "bus"].edge_attr[:, 0] = -0.5236
    data["bus", "ac_line", "bus"].edge_attr[:, 6] = torch.tensor(
        [0.5, 1.2, 2.5, 999.99]
    )

    metadata = (data.node_types, data.edge_types)
    in_channels = {nt: data[nt].x.size(1) for nt in data.node_types}
    edge_dim_dict = {
        ("bus", "ac_line", "bus"): 9,
        ("bus", "transformer", "bus"): 11,
    }
    edge_attr_dict = _extract_edge_attr_dict(data)

    for mode in (
        "none",
        "raw",
        "signed_log",
        "minmax",
        "zscore",
        "log_minmax",
        "log_zscore",
        "log_scaled",
    ):
        conv = EHGTConv(
            in_channels,
            32,
            metadata,
            heads=2,
            edge_dim_dict=edge_dim_dict,
            edge_attr_norm=mode,
        )
        for lin in conv.edge_k_lin.values():
            torch.nn.init.normal_(lin.weight, std=0.05)
        for lin in conv.edge_v_lin.values():
            torch.nn.init.normal_(lin.weight, std=0.05)

        normed = conv._normalize_edge_attr(data["bus", "ac_line", "bus"].edge_attr)
        assert torch.isfinite(normed).all(), f"Non-finite values in mode={mode}"
        if mode in ("minmax", "log_minmax"):
            assert torch.all(normed[:, 0] == 0.0)
            assert normed.min().item() >= -1e-6 and normed.max().item() <= 1.0 + 1e-6

        with torch.no_grad():
            out = conv(
                data.x_dict, data.edge_index_dict, edge_attr_dict=edge_attr_dict
            )
        assert all(torch.isfinite(v).all() for v in out.values() if v is not None)

        a = torch.tensor([[0.01], [0.02]])
        b = torch.tensor([[0.50]])
        edge_batch = torch.tensor([0, 0, 1])
        assert torch.allclose(
            conv._normalize_edge_attr(a),
            conv._normalize_edge_attr(torch.cat([a, b], dim=0), batch=edge_batch)[:2],
            atol=1e-6,
        )


def test_ehgt_conv_log_scaled_locality_and_validation():
    """Verify log_scaled encodes edges independently and validates arguments."""
    data = _build_dummy_hetero_data()
    metadata = (data.node_types, data.edge_types)
    in_channels = {nt: data[nt].x.size(1) for nt in data.node_types}

    conv = EHGTConv(
        in_channels,
        32,
        metadata,
        heads=2,
        edge_dim_dict={("bus", "ac_line", "bus"): 9},
        edge_attr_norm="log_scaled",
        edge_attr_scale=1e-3,
    )
    attr = torch.tensor([[0.05, 0.2, -0.3, 0.0, 10.0, 0.5, 1.0, 2.0, 0.08]] * 3)
    longer = attr.clone()
    longer[1] *= 4.0

    base = conv._normalize_edge_attr(attr)
    mod = conv._normalize_edge_attr(longer)
    assert torch.equal(base[[0, 2]], mod[[0, 2]])
    big = attr[1].abs() >= 0.05
    assert torch.allclose(
        (mod[1] - base[1]).abs()[big],
        torch.full((int(big.sum()),), math.log(4.0)),
        atol=0.02,
    )
    assert base[0, 3] == 0.0 and base[0, 2] < 0 and torch.isfinite(base).all()

    with pytest.raises(ValueError, match="edge_attr_scale"):
        EHGTConv(
            in_channels,
            32,
            metadata,
            heads=2,
            edge_attr_norm="log_scaled",
            edge_attr_scale=0.0,
        )
    with pytest.raises(ValueError, match="Unknown edge_attr_norm"):
        EHGTConv(
            in_channels,
            32,
            metadata,
            heads=2,
            edge_attr_norm="invalid_mode",
        )


def test_ehgt_handles_missing_edge_attr_and_missing_relation():
    """Verify EHGT handles None edge_attr_dict and graphs without transformers."""
    data = _build_dummy_hetero_data()
    metadata = (data.node_types, data.edge_types)
    in_channels = {nt: data[nt].x.size(1) for nt in data.node_types}
    edge_dim_dict = {
        ("bus", "ac_line", "bus"): 9,
        ("bus", "transformer", "bus"): 11,
    }
    model = EHGT(
        metadata=metadata,
        input_channels=in_channels,
        hidden_channels=16,
        num_layers=2,
        num_heads=2,
        edge_dim_dict=edge_dim_dict,
        edge_attr_norm="log_scaled",
    ).eval()

    with torch.no_grad():
        out_none = model(data.x_dict, data.edge_index_dict, None)
        assert out_none["bus"].shape == (10, 2)

        del data["bus", "transformer", "bus"]
        out_no_xfmr = model(
            data.x_dict, data.edge_index_dict, _extract_edge_attr_dict(data)
        )
        assert torch.isfinite(out_no_xfmr["bus"]).all()
        assert torch.isfinite(out_no_xfmr["generator"]).all()


def test_ehgt_with_demand_sum_rule_and_virtual_node():
    """Verify EHGT works with allnode_demand virtual node and demand sum rule."""
    d1 = _build_dummy_hetero_data(seed=1)
    d2 = _build_dummy_hetero_data(seed=2)

    base_meta = {
        "nodes": {nt: d1[nt].x.size(1) for nt in d1.node_types},
        "edges": {
            et: (
                d1[et].edge_attr.size(1)
                if getattr(d1[et], "edge_attr", None) is not None
                else 0
            )
            for et in d1.edge_types
        },
    }
    variant = make_variant("allnode_demand", demand_stats=((3.0, 0.5), (1.2, 0.2)))
    ext_meta = extend_metadata(base_meta, variant)
    batch = Batch.from_data_list([variant(d1), variant(d2)])

    model = EHGT(
        metadata=ext_meta,
        input_channels=ext_meta["nodes"],
        hidden_channels=16,
        out_channels=2,
        num_layers=2,
        num_heads=2,
        edge_attr_norm="log_scaled",
        edge_attr_scale=1e-3,
        use_demand_sum_rule=True,
    ).eval()

    for rel in (
        "bus__ac_line__bus",
        "bus__ac_line_rev__bus",
        "bus__transformer__bus",
        "bus__transformer_rev__bus",
    ):
        assert rel in model.convs[0].edge_k_lin

    with torch.no_grad():
        out = model(
            {k: v.float() for k, v in batch.x_dict.items()},
            batch.edge_index_dict,
            edge_attr_dict={
                k: v.float()
                for k, v in batch.edge_attr_dict.items()
                if v is not None
            },
            minmax_scaling=True,
            **hetero_batch_kwargs(batch),
        )
    assert out["bus"].shape == (20, 2)
    assert out["generator"].shape == (8, 2)
    assert torch.isfinite(out["bus"]).all()
    assert torch.isfinite(out["generator"]).all()


def test_modeler_loads_ehgt_json_roundtrip_and_predicts():
    """Verify Modeler loads an EHGT + VN config after JSON serialization."""
    d = _build_dummy_hetero_data(seed=3)
    base_meta = {
        "nodes": {nt: d[nt].x.size(1) for nt in d.node_types},
        "edges": {
            et: (
                d[et].edge_attr.size(1)
                if getattr(d[et], "edge_attr", None) is not None
                else 0
            )
            for et in d.edge_types
        },
    }
    demand_stats = ((2.5, 0.2), (0.8, 0.1))
    variant = make_variant("allnode_demand", demand_stats=demand_stats)
    ext_meta = extend_metadata(base_meta, variant)

    # Use tuple/list metadata (like real training checkpoints) plus stringified
    # tuple keys in edge_dim_dict (as json.dump produces in config.json).
    tuple_metadata = (
        list(ext_meta["nodes"].keys()),
        list(ext_meta["edges"].keys()),
    )
    edge_dim_dict = dict(ext_meta["edges"])

    torch.manual_seed(7)
    ref_model = EHGT(
        metadata=tuple_metadata,
        input_channels=ext_meta["nodes"],
        hidden_channels=16,
        num_layers=2,
        num_heads=2,
        edge_dim_dict=edge_dim_dict,
        edge_attr_norm="log_scaled",
        edge_attr_scale=0.001,
    ).eval()
    for conv in ref_model.convs:
        for lin in conv.edge_k_lin.values():
            torch.nn.init.normal_(lin.weight, std=0.2)
        for lin in conv.edge_v_lin.values():
            torch.nn.init.normal_(lin.weight, std=0.2)

    state_dict = ref_model.state_dict()
    raw_config = {
        "metadata": tuple_metadata,
        "input_channels": dict(ext_meta["nodes"]),
        "config": {
            "models": {
                "EHGT": {
                    "hidden_channels": 16,
                    "num_layers": 2,
                    "num_heads": 2,
                    "dropout": 0.0,
                    "edge_attr_norm": "log_scaled",
                    "edge_attr_scale": 0.001,
                    "edge_dim_dict": {str(k): v for k, v in edge_dim_dict.items()},
                }
            }
        },
        "minmax_scaling": True,
        "virtual_node": {
            "enabled": True,
            "variant": "allnode_demand",
            "demand_stats": {
                "pglib_opf_case14_ieee": [
                    list(demand_stats[0]),
                    list(demand_stats[1]),
                ],
                "pglib_opf_case30_ieee": [[5.0, 0.5], [1.5, 0.2]],
            },
        },
    }
    config_from_json = json.loads(json.dumps(raw_config))

    modeler = Modeler(
        torch.device("cpu"),
        fail_on_missing=True,
        verbose=False,
        case_name="pglib_opf_case14_ieee",
    )
    loaded_model, _ = modeler.load_model(config_from_json, state_dict)
    assert isinstance(loaded_model, EHGT)
    assert loaded_model.convs[0].edge_attr_norm == "log_scaled"
    assert loaded_model.convs[0].edge_attr_scale == 0.001
    assert "bus__ac_line_rev__bus" in loaded_model.convs[0].edge_k_lin

    # Modeler prediction must match reference model and respond to edge_attr.
    pred_base = modeler.predict_single(d)
    augmented = modeler.virtual_node_transform(d)
    with torch.no_grad():
        ref_out = ref_model(
            augmented.x_dict,
            augmented.edge_index_dict,
            augmented.edge_attr_dict,
            minmax_scaling=True,
        )
    for nt in ("bus", "generator"):
        assert torch.allclose(pred_base[nt], ref_out[nt], atol=1e-6)

    d_perturbed = d.clone()
    d_perturbed["bus", "ac_line", "bus"].edge_attr = (
        d["bus", "ac_line", "bus"].edge_attr * 10.0
    )
    pred_perturbed = modeler.predict_single(d_perturbed)
    assert not torch.allclose(pred_base["bus"], pred_perturbed["bus"])

    batch = Batch.from_data_list(
        [modeler.virtual_node_transform(d), modeler.virtual_node_transform(d_perturbed)]
    )
    batch_preds, _ = modeler.predict_batch(batch)
    assert batch_preds["bus"].shape == (20, 2)
    assert torch.allclose(batch_preds["bus"][:10], pred_base["bus"], atol=1e-5)


def test_use_graph_norm_true_is_rejected():
    """Verify unsupported use_graph_norm=True fails loudly instead of silently."""
    data = _build_dummy_hetero_data()
    metadata = (data.node_types, data.edge_types)
    in_channels = {nt: data[nt].x.size(1) for nt in data.node_types}

    with pytest.raises(ValueError, match="use_graph_norm=True"):
        EHGT(
            metadata=metadata,
            input_channels=in_channels,
            hidden_channels=16,
            num_layers=2,
            num_heads=2,
            use_graph_norm=True,
        )


def test_modeler_unknown_model_key_raises():
    """Verify config['models'] without EHGT/HGT/HeteroGNN raises KeyError."""
    data = _build_dummy_hetero_data()
    config = {
        "metadata": (data.node_types, data.edge_types),
        "input_channels": {nt: data[nt].x.size(1) for nt in data.node_types},
        "config": {"models": {"UnknownArch": {"hidden_channels": 16}}},
    }
    modeler = Modeler(torch.device("cpu"), verbose=False)
    with pytest.raises(KeyError, match="EHGT"):
        modeler.load_model(config, {})
