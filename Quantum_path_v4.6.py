#!/usr/bin/env python3
"""
V4.6 Dual-Stream Pair-Centric Hybrid UNI + Quantum WSI Model (cached pairs ready)
---------------------------------------------------------------------------------

Changes vs v4.51:
- Split shared adapter into two independent adapters: adapter_local and adapter_global.
- Explicit local/global split of the 32 UNI patches (first 16 local, last 16 global).
- Maintains cached-pair compatibility: can accept precomputed (B,16,30) pair features.
- Quantum layers and initialization are unchanged from v4.51 (uniform [-π, π] init).
"""

import math
import time
from typing import Tuple, Literal, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp
from qiskit.primitives import Estimator as BaseEstimator
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_machine_learning.connectors import TorchConnector
try:
    # Qiskit 0.46+ uses qiskit_algorithms for gradients
    from qiskit_algorithms.gradients import SPSAEstimatorGradient  # type: ignore
    _HAS_SPSA = True
except ImportError:
    try:
        from qiskit_machine_learning.gradients import SPSAEstimatorGradient  # type: ignore
        _HAS_SPSA = True
    except ImportError:
        SPSAEstimatorGradient = None
        _HAS_SPSA = False

# Try to import Qiskit Aer for speed
try:
    from qiskit_aer.primitives import Estimator as AerEstimator
    _HAS_AER = True
    print("[INFO] Qiskit Aer detected. Acceleration enabled.")
except ImportError:
    AerEstimator = None
    _HAS_AER = False
    print("[WARN] Qiskit Aer not found. Using base Python Estimator backend.")


# ===========================================================
# 1. Quantum Circuit Builders
# ===========================================================

def build_reuploading_circuit(
    num_qubits: int,
    input_dim: int,
    num_layers: int,
    num_weight_params_per_layer: int,
    feature_param_name: str = "x",
    weight_param_name: str = "theta",
) -> Tuple[QuantumCircuit, ParameterVector, ParameterVector]:
    x = ParameterVector(feature_param_name, input_dim)
    total_weight_params = num_layers * num_weight_params_per_layer
    theta = ParameterVector(weight_param_name, total_weight_params)

    qc = QuantumCircuit(num_qubits)

    # Special split-block design for Pair QNN (10 qubits, 30 features).
    if num_qubits == 10 and input_dim == 30:
        assert num_layers == 3, "Split-block design expects 3 layers for 15+15 features."

        local_feats = x[:15]    # indices 0-14
        global_feats = x[15:]   # indices 15-29

        def entangle_ring_block(start: int, end: int):
            for q in range(start, end):
                next_q = q + 1 if q + 1 <= end else start
                qc.cx(q, next_q)

        weight_index = 0

        for layer in range(num_layers):
            # Encode 5 local features onto qubits 0-4 for this layer
            for q in range(5):
                feat_idx = layer * 5 + q
                qc.ry(local_feats[feat_idx], q)

            # Encode 5 global features onto qubits 5-9 for this layer
            for q in range(5, 10):
                feat_idx = layer * 5 + (q - 5)
                qc.ry(global_feats[feat_idx], q)

            # Intra-block entanglement (separate rings)
            entangle_ring_block(0, 4)
            entangle_ring_block(5, 9)

            # Trainable RX then RZ on all qubits
            for q in range(num_qubits):
                qc.rx(theta[weight_index], q)
                weight_index += 1
            for q in range(num_qubits):
                qc.rz(theta[weight_index], q)
                weight_index += 1

        # Final fusion between blocks
        qc.cx(4, 5)
        qc.cx(9, 0)

    else:
        # Standard sequential loading and single-ring entanglement (used by WSI QNN).
        def entangle_ring():
            for q in range(num_qubits - 1):
                qc.cx(q, q + 1)
            if num_qubits > 1:
                qc.cx(num_qubits - 1, 0)

        weight_index = 0

        for layer in range(num_layers):
            for q in range(num_qubits):
                feat_idx = (layer * num_qubits + q) % input_dim
                qc.ry(x[feat_idx], q)

            entangle_ring()

            for q in range(num_qubits):
                qc.rx(theta[weight_index], q)
                weight_index += 1

            for q in range(num_qubits):
                qc.rz(theta[weight_index], q)
                weight_index += 1

    return qc, x, theta


def build_estimator_qnn(
    num_qubits: int,
    input_dim: int,
    num_layers: int,
    out_qubits: int,
    feature_param_name: str = "x",
    weight_param_name: str = "theta",
    backend_type: Literal["base", "aer"] = "aer" if _HAS_AER else "base",
    use_spsa: bool = False,
    max_parallel_threads: int = 0,
) -> EstimatorQNN:
    num_weight_params_per_layer = 2 * num_qubits

    qc, x_params, theta_params = build_reuploading_circuit(
        num_qubits=num_qubits,
        input_dim=input_dim,
        num_layers=num_layers,
        num_weight_params_per_layer=num_weight_params_per_layer,
        feature_param_name=feature_param_name,
        weight_param_name=weight_param_name,
    )

    observables = []
    for i in range(out_qubits):
        pauli = ["I"] * num_qubits
        pauli[i] = "Z"
        op = SparsePauliOp.from_list([("".join(pauli), 1.0)])
        observables.append(op)

    if backend_type == "aer" and _HAS_AER:
        estimator = AerEstimator(run_options={"shots": None, "max_parallel_threads": max_parallel_threads}, approximation=True)
    else:
        estimator = BaseEstimator()

    gradient = None
    if use_spsa:
        if not _HAS_SPSA:
            raise ImportError("qiskit_machine_learning.gradients.SPSAEstimatorGradient not available. Install compatible qiskit-machine-learning or disable --use-spsa.")
        gradient = SPSAEstimatorGradient(estimator, epsilon=0.1)

    qnn = EstimatorQNN(
        circuit=qc,
        input_params=x_params,
        weight_params=theta_params,
        observables=observables,
        estimator=estimator,
        gradient=gradient,
    )
    return qnn


# ===========================================================
# 2. PyTorch Quantum Layers
# ===========================================================

class PairQNNLayer(nn.Module):
    def __init__(self, input_dim: int, output_dim: int = 8, backend_type: str = "aer", use_spsa: bool = False, max_parallel_threads: int = 0):
        super().__init__()
        self.qnn = build_estimator_qnn(
            num_qubits=10,
            input_dim=input_dim,
            num_layers=3,
            out_qubits=output_dim,
            feature_param_name="x_pair",
            weight_param_name="th_pair",
            backend_type=backend_type,
            use_spsa=use_spsa,
            max_parallel_threads=max_parallel_threads,
        )
        init_weights = (2 * np.pi * torch.rand(self.qnn.num_weights, dtype=torch.double)) - np.pi
        self.layer = TorchConnector(self.qnn, initial_weights=init_weights)
        self.layer.to(torch.double)
        self.layer.input_gradients = False  # speed: no grads wrt inputs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)


class WSIQNNLayer(nn.Module):
    def __init__(self, input_dim: int, output_dim: int = 2, backend_type: str = "aer", use_spsa: bool = False, max_parallel_threads: int = 0):
        super().__init__()
        self.qnn = build_estimator_qnn(
            num_qubits=8,
            input_dim=input_dim,
            num_layers=4,
            out_qubits=output_dim,
            feature_param_name="x_wsi",
            weight_param_name="th_wsi",
            backend_type=backend_type,
            use_spsa=use_spsa,
            max_parallel_threads=max_parallel_threads,
        )
        init_weights = (2 * np.pi * torch.rand(self.qnn.num_weights, dtype=torch.double)) - np.pi
        self.layer = TorchConnector(self.qnn, initial_weights=init_weights)
        self.layer.to(torch.double)
        self.layer.input_gradients = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)


# ===========================================================
# 3. Gated Attention Pooling (MIL-style)
# ===========================================================

class GatedAttentionPooling(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.attention_V = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.Tanh(),
        )
        self.attention_U = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.Sigmoid(),
        )
        self.attention_weights = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor):
        A_V = self.attention_V(x)
        A_U = self.attention_U(x)
        A = self.attention_weights(A_V * A_U)
        A = torch.softmax(A, dim=1)
        M = torch.sum(x * A, dim=1)
        return M, A


# ===========================================================
# 4. Main V4.6 Dual-Stream Model (supports cached pairs)
# ===========================================================

class QuantumWSIModel_V4_6(nn.Module):
    def __init__(
        self,
        uni_feat_dim: int = 1024,
        num_patches: int = 32,
        pair_emb_dim: int = 8,
        wsi_emb_dim: int = 2,
        num_classes: int = 2,
        backend_type: Literal["base", "aer"] = "aer" if _HAS_AER else "base",
        use_spsa: bool = False,
        max_parallel_threads: int = 0,
        use_cached_pairs: bool = False,
    ):
        super().__init__()

        assert num_patches % 2 == 0, "num_patches must be even (2 * num_pairs)."
        self.uni_feat_dim = uni_feat_dim
        self.num_patches = num_patches
        self.num_pairs = num_patches // 2
        self.pair_emb_dim = pair_emb_dim
        self.wsi_emb_dim = wsi_emb_dim
        self.num_classes = num_classes
        self.use_cached_pairs = use_cached_pairs

        # Dual adapters (independent weights)
        self.adapter_local = nn.Sequential(
            nn.Linear(uni_feat_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 15),
            nn.Tanh(),
        )
        self.adapter_global = nn.Sequential(
            nn.Linear(uni_feat_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 15),
            nn.Tanh(),
        )
        self.internal_dim = 15

        self.pair_qnn = PairQNNLayer(
            input_dim=self.internal_dim * 2,
            output_dim=pair_emb_dim,
            backend_type=backend_type,
            use_spsa=use_spsa,
            max_parallel_threads=max_parallel_threads,
        )

        self.pooling = GatedAttentionPooling(input_dim=pair_emb_dim)
        self.wsi_norm = nn.LayerNorm(pair_emb_dim)

        self.wsi_qnn = WSIQNNLayer(
            input_dim=pair_emb_dim,
            output_dim=wsi_emb_dim,
            backend_type=backend_type,
            use_spsa=use_spsa,
            max_parallel_threads=max_parallel_threads,
        )

        self.classifier = nn.Linear(wsi_emb_dim, num_classes)

    def freeze_adapters(self):
        for p in self.adapter_local.parameters():
            p.requires_grad = False
        for p in self.adapter_global.parameters():
            p.requires_grad = False

    def forward(self, x_uni: torch.Tensor, return_embedding: bool = False, return_attention: bool = False):
        """
        If use_cached_pairs: x_uni is (B, 16, 30) precomputed pairs.
        Else: x_uni is (B, 32, 1024) raw UNI features.
        """
        if self.use_cached_pairs:
            pair_feats = x_uni.to(torch.double)
            num_pairs = pair_feats.shape[1]
        else:
            B, P, D = x_uni.shape
            assert P == self.num_patches, f"Expected {self.num_patches} patches, got {P}"
            assert D == self.uni_feat_dim, f"Expected feat_dim {self.uni_feat_dim}, got {D}"
            num_pairs = self.num_pairs

            local_raw = x_uni[:, :num_pairs, :]   # (B,16,1024)
            global_raw = x_uni[:, num_pairs:, :]  # (B,16,1024)

            flat_local = local_raw.reshape(B * num_pairs, D)
            flat_global = global_raw.reshape(B * num_pairs, D)

            local_feats = self.adapter_local(flat_local) * (math.pi / 2.0)
            global_feats = self.adapter_global(flat_global) * (math.pi / 2.0)

            local_feats = local_feats.reshape(B, num_pairs, self.internal_dim)
            global_feats = global_feats.reshape(B, num_pairs, self.internal_dim)

            pair_feats = torch.cat([local_feats, global_feats], dim=-1).to(torch.double)  # (B,16,30)

        B = pair_feats.shape[0]
        pair_feats_flat = pair_feats.reshape(B * num_pairs, -1)
        pair_emb_flat = self.pair_qnn(pair_feats_flat)
        pair_emb = pair_emb_flat.reshape(B, num_pairs, self.pair_emb_dim).to(torch.float32)

        wsi_feat, attn_weights = self.pooling(pair_emb)
        wsi_feat = self.wsi_norm(wsi_feat)
        wsi_input = wsi_feat.to(torch.double)

        wsi_emb = self.wsi_qnn(wsi_input)
        logits = self.classifier(wsi_emb.to(torch.float32))

        outputs = (logits,)
        if return_embedding:
            outputs += (wsi_emb,)
        if return_attention:
            outputs += (attn_weights,)
        if len(outputs) == 1:
            return outputs[0]
        return outputs


# Dummy smoke (unused in runner)
def run_smoke_test():
    print("=== Starting Smoke Test for V4.6 Dual-Stream Model (cached pairs) ===")
    BATCH_SIZE = 2
    NUM_PAIRS = 16
    DEVICE = torch.device("cpu")
    x_dummy = torch.randn(BATCH_SIZE, NUM_PAIRS, 30, device=DEVICE)
    y_dummy = torch.tensor([0, 1], dtype=torch.long, device=DEVICE)
    model = QuantumWSIModel_V4_6(
        uni_feat_dim=1024,
        num_patches=32,
        backend_type="base",
        use_cached_pairs=True,
    ).to(DEVICE)
    logits = model(x_dummy)
    criterion = nn.CrossEntropyLoss()
    loss = criterion(logits, y_dummy)
    loss.backward()
    print("=== Smoke Test Passed ===")


if __name__ == "__main__":
    run_smoke_test()
