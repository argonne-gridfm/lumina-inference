"""Enhanced Heterogeneous Graph Transformer (EHGT) convolution operator.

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

import ast
import math
from typing import Dict, List, Optional, Tuple, Union

import torch
from torch import Tensor
from torch.nn import ModuleDict, Parameter
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.dense import HeteroDictLinear, HeteroLinear, Linear
from torch_geometric.nn.inits import ones, zeros
from torch_geometric.nn.parameter_dict import ParameterDict
from torch_geometric.typing import Adj, EdgeType, Metadata, NodeType
from torch_geometric.utils import scatter, softmax
from torch_geometric.utils.hetero import construct_bipartite_edge_index


def _parse_edge_dim_dict(
    edge_dim_dict: Optional[Dict[Union[EdgeType, str, List[str]], int]],
) -> Dict[Union[EdgeType, str], int]:
    """Normalize edge_dim_dict keys, parsing JSON-stringified tuples."""
    parsed: Dict[Union[EdgeType, str], int] = {}
    for key, value in (edge_dim_dict or {}).items():
        if isinstance(key, list):
            key = tuple(key)
        elif isinstance(key, str) and key.startswith("("):
            key = ast.literal_eval(key)
        parsed[key] = value
    return parsed


class EHGTConv(MessagePassing):
    r"""Enhanced Heterogeneous Graph Transformer (EHGT) convolution operator.

    Extends standard ``HGTConv`` to incorporate multi-dimensional edge
    attributes (``edge_attr``) while maintaining architectural and
    ``state_dict`` compatibility with pretrained HGT models.

    Key features:
    - Maintains exact parameter names and shapes of standard HGT (``kqv_lin``,
      ``out_lin``, ``k_rel``, ``v_rel``, ``skip``, ``p_rel``).
    - Introduces relation-specific edge attribute projections
      (``edge_k_lin``, ``edge_v_lin``) initialized to zero.
    - When edge projections are zero-initialized or ``edge_attr_dict`` is
      omitted, the forward pass is numerically identical to PyG's ``HGTConv``.
    - Automatically handles heterogeneous graphs where only a subset of edge
      types carry attributes (e.g., physical transmission lines vs. logical
      links).

    Args:
        in_channels (int or Dict[str, int]): Size of each input sample of every
            node type.
        out_channels (int): Size of each output sample.
        metadata (Tuple[List[str], List[Tuple[str, str, str]]]): Node and edge
            types metadata.
        heads (int, optional): Number of multi-head-attention heads.
            Defaults to 1.
        edge_dim_dict (Dict[Tuple[str, str, str], int], optional): Mapping from
            edge type to feature dimension. Defaults to None.
        edge_attr_norm (str, optional): Stateless per-relation normalization
            applied to ``edge_attr`` before linear projection. One of
            ``"none"``, ``"raw"``, ``"signed_log"``, ``"minmax"``,
            ``"zscore"``, ``"log_minmax"`` (default), ``"log_zscore"``, or
            ``"log_scaled"`` (``sign(a) * log1p(|a| / edge_attr_scale)`` per
            value: no per-graph statistics, so changing one edge's parameters
            changes only that edge's encoding).
        edge_attr_scale (float, optional): Positive scale for ``"log_scaled"``.
            Defaults to ``1e-3``.
        **kwargs (optional): Additional arguments for ``MessagePassing``.

    References:
        - Heterogeneous Graph Transformer: https://arxiv.org/abs/2003.01332
        - PyG ``HGTConv``:
          https://pytorch-geometric.readthedocs.io/en/stable/_modules/torch_geometric/nn/conv/hgt_conv.html#HGTConv
    """

    VALID_EDGE_NORMS = (
        "none",
        "raw",
        "signed_log",
        "minmax",
        "zscore",
        "log_minmax",
        "log_zscore",
        "log_scaled",
    )

    def __init__(
        self,
        in_channels: Union[int, Dict[str, int]],
        out_channels: int,
        metadata: Metadata,
        heads: int = 1,
        edge_dim_dict: Optional[Dict[EdgeType, int]] = None,
        edge_attr_norm: str = "log_minmax",
        edge_attr_scale: float = 1e-3,
        **kwargs,
    ):
        super().__init__(aggr="add", node_dim=0, **kwargs)

        norm_mode = str(edge_attr_norm or "none").strip().lower()
        if norm_mode not in self.VALID_EDGE_NORMS:
            raise ValueError(
                f"Unknown edge_attr_norm={edge_attr_norm!r}. "
                f"Expected one of {self.VALID_EDGE_NORMS}."
            )
        self.edge_attr_norm = "none" if norm_mode == "raw" else norm_mode
        scale_val = float(edge_attr_scale)
        if not math.isfinite(scale_val) or scale_val <= 0.0:
            raise ValueError(
                f"edge_attr_scale must be positive, got {edge_attr_scale!r}"
            )
        self.edge_attr_scale = scale_val

        if out_channels % heads != 0:
            raise ValueError(
                f"'out_channels' (got {out_channels}) must be divisible by the "
                f"number of heads (got {heads})"
            )

        node_types = list(metadata[0])
        edge_types = [
            tuple(et) if isinstance(et, list) else et for et in metadata[1]
        ]

        if not isinstance(in_channels, dict):
            in_channels = {node_type: in_channels for node_type in node_types}

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.node_types = node_types
        self.edge_types = edge_types
        self.edge_types_map = {
            edge_type: i for i, edge_type in enumerate(edge_types)
        }

        self.dst_node_types = {key[-1] for key in self.edge_types}

        self.kqv_lin = HeteroDictLinear(self.in_channels, self.out_channels * 3)
        self.out_lin = HeteroDictLinear(
            self.out_channels, self.out_channels, types=self.node_types
        )

        dim = out_channels // heads
        num_types = heads * len(self.edge_types)

        self.k_rel = HeteroLinear(dim, dim, num_types, bias=False, is_sorted=True)
        self.v_rel = HeteroLinear(dim, dim, num_types, bias=False, is_sorted=True)

        self.skip = ParameterDict(
            {
                node_type: Parameter(torch.empty(1))
                for node_type in self.node_types
            }
        )

        self.p_rel = ParameterDict()
        for edge_type in self.edge_types:
            edge_type_str = "__".join(edge_type)
            self.p_rel[edge_type_str] = Parameter(torch.empty(1, heads))

        # Relation-specific edge attribute projections
        self.edge_dim_dict = _parse_edge_dim_dict(edge_dim_dict)
        self.edge_k_lin = ModuleDict()
        self.edge_v_lin = ModuleDict()

        for edge_type in self.edge_types:
            edge_type_tuple = tuple(edge_type)
            edge_type_str = "__".join(edge_type_tuple)
            edge_dim = self.edge_dim_dict.get(
                edge_type_tuple, self.edge_dim_dict.get(edge_type_str, 0)
            )
            if edge_dim and edge_dim > 0:
                self.edge_k_lin[edge_type_str] = Linear(
                    edge_dim, out_channels, bias=False
                )
                self.edge_v_lin[edge_type_str] = Linear(
                    edge_dim, out_channels, bias=False
                )

        self.reset_parameters()

    def reset_parameters(self):
        """Reset learnable parameters of the EHGT convolution."""
        super().reset_parameters()
        self.kqv_lin.reset_parameters()
        self.out_lin.reset_parameters()
        self.k_rel.reset_parameters()
        self.v_rel.reset_parameters()
        ones(self.skip)
        ones(self.p_rel)
        # Zero-initialize edge projections for seamless HGT compatibility
        for lin in self.edge_k_lin.values():
            zeros(lin.weight)
        for lin in self.edge_v_lin.values():
            zeros(lin.weight)

    def _cat(self, x_dict: Dict[str, Tensor]) -> Tuple[Tensor, Dict[str, int]]:
        """Concatenate node features across node types."""
        cumsum = 0
        outs: List[Tensor] = []
        offset: Dict[str, int] = {}
        for key, x in x_dict.items():
            outs.append(x)
            offset[key] = cumsum
            cumsum += x.size(0)
        return torch.cat(outs, dim=0), offset

    def _construct_src_node_feat(
        self,
        k_dict: Dict[str, Tensor],
        v_dict: Dict[str, Tensor],
        edge_index_dict: Dict[EdgeType, Adj],
    ) -> Tuple[Tensor, Tensor, Dict[EdgeType, int]]:
        """Construct source node representations with relation-specific weights."""
        cumsum = 0
        num_edge_types = len(self.edge_types)
        H, D = self.heads, self.out_channels // self.heads

        ks: List[Tensor] = []
        vs: List[Tensor] = []
        type_list: List[Tensor] = []
        offset: Dict[EdgeType, int] = {}

        for edge_type in edge_index_dict.keys():
            src = edge_type[0]
            N = k_dict[src].size(0)
            offset[edge_type] = cumsum
            cumsum += N

            edge_type_offset = self.edge_types_map[edge_type]
            type_vec = (
                torch.arange(H, dtype=torch.long, device=k_dict[src].device)
                .view(-1, 1)
                .repeat(1, N)
                * num_edge_types
                + edge_type_offset
            )

            type_list.append(type_vec)
            ks.append(k_dict[src])
            vs.append(v_dict[src])

        ks = torch.cat(ks, dim=0).transpose(0, 1).reshape(-1, D)
        vs = torch.cat(vs, dim=0).transpose(0, 1).reshape(-1, D)
        type_vec = torch.cat(type_list, dim=1).flatten()

        k = self.k_rel(ks, type_vec).view(H, -1, D).transpose(0, 1)
        v = self.v_rel(vs, type_vec).view(H, -1, D).transpose(0, 1)

        return k, v, offset

    def _normalize_edge_attr(
        self, attr: Tensor, batch: Optional[Tensor] = None
    ) -> Tensor:
        """Apply per-relation normalization to ``attr`` (per-graph if ``batch`` is given)."""
        mode = self.edge_attr_norm
        if mode == "none" or attr.numel() == 0:
            return attr
        if mode == "log_scaled":
            return torch.sign(attr) * torch.log1p(
                attr.abs() / self.edge_attr_scale
            )

        x = (
            torch.sign(attr) * torch.log1p(attr.abs())
            if mode in ("signed_log", "log_minmax", "log_zscore")
            else attr
        )
        if mode == "signed_log":
            return x
        if mode in ("minmax", "log_minmax"):
            if batch is not None and batch.numel() == x.size(0):
                emin = scatter(x, batch, dim=0, reduce="min")[batch]
                emax = scatter(x, batch, dim=0, reduce="max")[batch]
            else:
                emin = x.min(dim=0, keepdim=True).values
                emax = x.max(dim=0, keepdim=True).values
            span = emax - emin
            return torch.where(
                span > 1e-6,
                (x - emin) / span.clamp_min(1e-6),
                torch.zeros_like(x),
            )
        if mode in ("zscore", "log_zscore"):
            if batch is not None and batch.numel() == x.size(0):
                mean = scatter(x, batch, dim=0, reduce="mean")[batch]
                std = (
                    scatter((x - mean).pow(2), batch, dim=0, reduce="mean")[
                        batch
                    ]
                    .clamp_min(1e-12)
                    .sqrt()
                )
            else:
                mean = x.mean(dim=0, keepdim=True)
                std = x.std(dim=0, keepdim=True, unbiased=False)
            return torch.where(
                std > 1e-6,
                (x - mean) / std.clamp_min(1e-6),
                torch.zeros_like(x),
            )
        return x

    def _construct_edge_feat(
        self,
        edge_index_dict: Dict[EdgeType, Adj],
        edge_attr_dict: Optional[Dict[EdgeType, Tensor]] = None,
        batch_dict: Optional[Dict[NodeType, Tensor]] = None,
        dtype: torch.dtype = torch.float32,
    ) -> Tuple[Optional[Tensor], Optional[Tensor]]:
        """Construct and project edge attributes aligned with bipartite edge indexing."""
        if edge_attr_dict is None or len(self.edge_k_lin) == 0:
            return None, None

        H, D = self.heads, self.out_channels // self.heads
        e_k_list: List[Tensor] = []
        e_v_list: List[Tensor] = []
        has_any_edge_feat = False

        for edge_type in edge_index_dict.keys():
            num_edges = edge_index_dict[edge_type].size(1)
            edge_type_str = "__".join(edge_type)
            attr = edge_attr_dict.get(edge_type, None)

            if attr is not None and edge_type_str in self.edge_k_lin:
                src_batch = (
                    batch_dict.get(edge_type[0])
                    if batch_dict is not None
                    else None
                )
                edge_batch = (
                    src_batch[edge_index_dict[edge_type][0]]
                    if src_batch is not None
                    else None
                )
                attr_f = self._normalize_edge_attr(
                    attr.float(), batch=edge_batch
                )
                ek = self.edge_k_lin[edge_type_str](attr_f).view(-1, H, D)
                ev = self.edge_v_lin[edge_type_str](attr_f).view(-1, H, D)
                dtype = ek.dtype
                e_k_list.append(ek)
                e_v_list.append(ev)
                has_any_edge_feat = True
            else:
                device = edge_index_dict[edge_type].device
                e_k_list.append(
                    torch.zeros((num_edges, H, D), dtype=dtype, device=device)
                )
                e_v_list.append(
                    torch.zeros((num_edges, H, D), dtype=dtype, device=device)
                )

        if not has_any_edge_feat:
            return None, None

        e_k = torch.cat(e_k_list, dim=0)
        e_v = torch.cat(e_v_list, dim=0)
        return e_k, e_v

    def forward(
        self,
        x_dict: Dict[NodeType, Tensor],
        edge_index_dict: Dict[EdgeType, Adj],
        edge_attr_dict: Optional[Dict[EdgeType, Tensor]] = None,
        batch_dict: Optional[Dict[NodeType, Tensor]] = None,
    ) -> Dict[NodeType, Optional[Tensor]]:
        r"""Forward pass of EHGTConv.

        Args:
            x_dict (Dict[NodeType, Tensor]): Node features for each node type.
            edge_index_dict (Dict[EdgeType, Adj]): Edge indices for each edge
                type.
            edge_attr_dict (Dict[EdgeType, Tensor], optional): Edge features for
                each edge type. Defaults to None.
            batch_dict (Dict[NodeType, Tensor], optional): Per-node-type graph
                indices for per-graph edge attribute normalization.
                Defaults to None.

        Returns:
            Dict[NodeType, Optional[Tensor]]: Output node embeddings per node
            type.
        """
        F_dim = self.out_channels
        H = self.heads
        D = F_dim // H

        k_dict, q_dict, v_dict, out_dict = {}, {}, {}, {}

        # 1. Compute K, Q, V for each node type
        kqv_dict = self.kqv_lin(x_dict)
        for key, val in kqv_dict.items():
            k, q, v = torch.tensor_split(val, 3, dim=1)
            k_dict[key] = k.view(-1, H, D)
            q_dict[key] = q.view(-1, H, D)
            v_dict[key] = v.view(-1, H, D)

        q, dst_offset = self._cat(q_dict)
        k, v, src_offset = self._construct_src_node_feat(
            k_dict, v_dict, edge_index_dict
        )

        # 2. Build global bipartite edge index and relation priors
        edge_index, p_rel_expanded = construct_bipartite_edge_index(
            edge_index_dict,
            src_offset,
            dst_offset,
            edge_attr_dict=self.p_rel,
            num_nodes=k.size(0),
        )

        # 3. Project edge features
        e_k, e_v = self._construct_edge_feat(
            edge_index_dict, edge_attr_dict, batch_dict=batch_dict, dtype=k.dtype
        )

        # 4. Propagate message passing
        out = self.propagate(
            edge_index,
            k=k,
            q=q,
            v=v,
            p_rel=p_rel_expanded,
            e_k=e_k,
            e_v=e_v,
        )

        # 5. Reconstruct destination node embeddings
        for node_type, start_offset in dst_offset.items():
            end_offset = start_offset + q_dict[node_type].size(0)
            if node_type in self.dst_node_types:
                out_dict[node_type] = out[start_offset:end_offset]

        # 6. Target node projection & non-linearity
        a_dict = self.out_lin(
            {
                k: torch.nn.functional.gelu(v) if v is not None else v
                for k, v in out_dict.items()
            }
        )

        for node_type in out_dict:
            out = a_dict[node_type]
            if out.size(-1) == x_dict[node_type].size(-1):
                alpha = self.skip[node_type].sigmoid()
                out = alpha * out + (1 - alpha) * x_dict[node_type]
            out_dict[node_type] = out

        return out_dict

    def message(
        self,
        k_j: Tensor,
        q_i: Tensor,
        v_j: Tensor,
        p_rel: Tensor,
        e_k: Optional[Tensor],
        e_v: Optional[Tensor],
        index: Tensor,
        ptr: Optional[Tensor],
        size_i: Optional[int],
    ) -> Tensor:
        """Compute message passing with edge-modulated attention and values."""
        if e_k is not None:
            k_j = k_j + e_k
        if e_v is not None:
            v_j = v_j + e_v

        alpha = (q_i * k_j).sum(dim=-1) * p_rel
        alpha = alpha / math.sqrt(q_i.size(-1))
        alpha = softmax(alpha, index, ptr, size_i)
        out = v_j * alpha.view(-1, self.heads, 1)
        return out.view(-1, self.out_channels)

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(-1, {self.out_channels}, "
            f"heads={self.heads}, num_edge_lins={len(self.edge_k_lin)})"
        )
