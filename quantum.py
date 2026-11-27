"""Quantum layer for the hybrid model: two interchangeable backends.

Circuit (same as the original qnn.py, Fig. 4 of the AIIoT 2025 paper):
    H on every qubit
    RY(x_i) angle-encoding of the 8 pre-net features
    repeat q_depth times:
        CNOT ladder on even pairs (0-1, 2-3, ...), then odd pairs (1-2, 3-4, ...)
        trainable RY(theta[layer, i]) on every qubit
    measure <Z_i> on every qubit

Backends
--------
* "torch"     : TorchStatevectorQNN — a batched state-vector simulator written
                directly in PyTorch. Runs on whatever device the module is on
                (GPU included), gradients via ordinary autograd (backprop).
                Every gate in this circuit (H, RY, CNOT) is real-valued, so the
                state is kept as real float32 amplitudes: exact, and half the
                memory/compute of complex64.
* "pennylane" : the original PennyLane default.qubit + TorchLayer (reference
                implementation; used to verify the torch backend and for
                profiling comparisons).

State layout for the torch backend: tensor of shape (B, 2, 2, ..., 2) with one
axis per qubit; axis (1 + w) is wire w, which matches PennyLane's wire order
(wire 0 = most significant bit).
"""
import math

import torch
from torch import nn


# --------------------------------------------------------------------------- #
# Pure-PyTorch state-vector simulator
# --------------------------------------------------------------------------- #
def _ry_matrix(theta: torch.Tensor) -> torch.Tensor:
    """RY(theta) = [[cos t/2, -sin t/2], [sin t/2, cos t/2]]. theta: (...,) -> (..., 2, 2)."""
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)


def apply_1q(state: torch.Tensor, gate: torch.Tensor, wire: int) -> torch.Tensor:
    """Apply a single-qubit gate. gate: (2,2) shared, or (B,2,2) per-sample."""
    ax = wire + 1
    s = state.movedim(ax, -1)  # (B, ..., 2)
    shp = s.shape
    s = s.reshape(shp[0], -1, 2)  # (B, M, 2)
    if gate.dim() == 2:
        s = s @ gate.transpose(0, 1)
    else:
        s = torch.einsum("bij,bmj->bmi", gate, s)
    return s.reshape(shp).movedim(-1, ax)


def apply_cnot(state: torch.Tensor, control: int, target: int) -> torch.Tensor:
    """CNOT: in the control=1 half of the state, swap target 0<->1 (a flip)."""
    c_ax, t_ax = control + 1, target + 1
    s0 = state.narrow(c_ax, 0, 1)
    s1 = state.narrow(c_ax, 1, 1).flip(t_ax)
    return torch.cat([s0, s1], dim=c_ax)


def expval_z_all(state: torch.Tensor, n_qubits: int) -> torch.Tensor:
    """<Z_w> for every wire w -> (B, n_qubits)."""
    probs = state.pow(2)
    out = []
    all_axes = list(range(1, n_qubits + 1))
    for w in range(n_qubits):
        p = probs.sum(dim=[a for a in all_axes if a != w + 1])  # (B, 2)
        out.append(p[:, 0] - p[:, 1])
    return torch.stack(out, dim=1)


def entangling_pairs(n_qubits: int):
    return [(i, i + 1) for i in range(0, n_qubits - 1, 2)] + [
        (i, i + 1) for i in range(1, n_qubits - 1, 2)
    ]


class TorchStatevectorQNN(nn.Module):
    """GPU-capable drop-in replacement for the PennyLane TorchLayer."""

    def __init__(self, n_qubits: int = 8, q_depth: int = 6):
        super().__init__()
        self.n_qubits, self.q_depth = n_qubits, q_depth
        # Same init as qml.qnn.TorchLayer: U(0, 2*pi)
        self.weights = nn.Parameter(torch.rand(q_depth, n_qubits) * 2 * math.pi)
        h = torch.tensor([[1.0, 1.0], [1.0, -1.0]]) / math.sqrt(2.0)
        # constant, not saved: keeps state_dict identical to the PennyLane TorchLayer
        self.register_buffer("hadamard", h, persistent=False)
        self.pairs = entangling_pairs(n_qubits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_qubits) encoding angles. Simulation always in float32.
        x = x.float()
        B, n = x.shape[0], self.n_qubits
        state = torch.zeros((B,) + (2,) * n, device=x.device, dtype=torch.float32)
        state.view(B, -1)[:, 0] = 1.0  # |00...0>
        for w in range(n):
            state = apply_1q(state, self.hadamard, w)
        enc = _ry_matrix(x)  # (B, n, 2, 2)
        for w in range(n):
            state = apply_1q(state, enc[:, w], w)
        theta = _ry_matrix(self.weights)  # (depth, n, 2, 2)
        for layer in range(self.q_depth):
            for c, t in self.pairs:
                state = apply_cnot(state, c, t)
            for w in range(n):
                state = apply_1q(state, theta[layer, w], w)
        return expval_z_all(state, n)


# --------------------------------------------------------------------------- #
# PennyLane reference backend
# --------------------------------------------------------------------------- #
def make_pennylane_layer(n_qubits: int = 8, q_depth: int = 6, device_name: str = "default.qubit",
                         start_state_device=None):
    """PennyLane TorchLayer for the circuit.

    start_state_device: if set (e.g. "cuda"), the circuit begins with
    qml.StatePrep(|0...0>) built ON that device. default.qubit otherwise creates
    its initial state on the CPU, which crashes when inputs/weights are CUDA
    tensors (PennyLane 0.45). Mathematically identical circuit.
    """
    import pennylane as qml

    dev = qml.device(device_name, wires=n_qubits)
    pairs = entangling_pairs(n_qubits)
    diff = "backprop" if device_name == "default.qubit" else "adjoint"
    zero = None
    if start_state_device is not None:
        zero = torch.zeros(2**n_qubits, dtype=torch.complex64, device=start_state_device)
        zero[0] = 1

    @qml.qnode(dev, interface="torch", diff_method=diff)
    def circuit(inputs, weights):
        if zero is not None:
            qml.StatePrep(zero, wires=range(n_qubits))
        for i in range(n_qubits):
            qml.Hadamard(wires=i)
        for i in range(n_qubits):
            qml.RY(inputs[..., i], wires=i)
        for layer in range(q_depth):
            for c, t in pairs:
                qml.CNOT(wires=[c, t])
            for i in range(n_qubits):
                qml.RY(weights[layer, i], wires=i)
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return qml.qnn.TorchLayer(circuit, {"weights": (q_depth, n_qubits)})


class CPUQuantumLayer(nn.Module):
    """Pins a PennyLane TorchLayer to the CPU inside an otherwise-GPU model.

    PennyLane's default.qubit (0.45) builds its initial state on the CPU, so a
    TorchLayer moved to CUDA crashes with a device mismatch. This wrapper ignores
    .to()/.cuda() for the circuit, ships activations host<->device around it, and
    exposes the circuit parameter as `weights` so the state_dict keys match
    TorchStatevectorQNN (checkpoints are interchangeable between backends).
    """

    def __init__(self, layer: nn.Module):
        super().__init__()
        object.__setattr__(self, "_layer", layer)  # hidden: avoid double registration
        self.weights = layer.weights  # same Parameter object the qnode uses

    def _apply(self, fn, recurse=True):
        return self  # stay on CPU / original dtype

    def forward(self, x):
        # .cpu() / .to() are differentiable, so gradients flow back to the GPU pre-net
        return self._layer(x.cpu()).to(x.device)


def make_quantum_layer(backend: str, n_qubits: int = 8, q_depth: int = 6) -> nn.Module:
    if backend == "torch":
        return TorchStatevectorQNN(n_qubits, q_depth)
    if backend == "pennylane":
        return CPUQuantumLayer(make_pennylane_layer(n_qubits, q_depth))
    if backend == "pennylane-gpu":  # default.qubit on CUDA via the StatePrep workaround
        return make_pennylane_layer(n_qubits, q_depth, start_state_device="cuda")
    if backend == "lightning":  # lightning.qubit (C++, CPU), adjoint gradients
        return CPUQuantumLayer(make_pennylane_layer(n_qubits, q_depth, "lightning.qubit"))
    if backend == "lightning-gpu":  # lightning.gpu (NVIDIA cuStateVec), adjoint gradients.
        # Takes/returns host tensors; no batch broadcasting -> one circuit execution per sample.
        return CPUQuantumLayer(make_pennylane_layer(n_qubits, q_depth, "lightning.gpu"))
    raise ValueError(f"unknown quantum backend {backend!r}")


if __name__ == "__main__":
    # Correctness check: torch backend vs PennyLane, forward and gradients.
    torch.manual_seed(0)
    for n, d in [(4, 2), (8, 6)]:
        ref = make_pennylane_layer(n, d)
        ours = TorchStatevectorQNN(n, d)
        with torch.no_grad():
            ours.weights.copy_(ref.weights.detach().float())
        x = (torch.rand(5, n) * math.pi - math.pi / 2).requires_grad_(True)
        x2 = x.detach().clone().double().requires_grad_(True)
        y_ref = ref(x2)
        y = ours(x)
        y_ref.sum().backward()
        y.sum().backward()
        print(
            f"n={n} depth={d}: max|fwd diff|={(y.double() - y_ref).abs().max():.2e}  "
            f"max|dx diff|={(x.grad.double() - x2.grad).abs().max():.2e}  "
            f"max|dW diff|={(ours.weights.grad.double() - ref.weights.grad.double()).abs().max():.2e}"
        )
    if torch.cuda.is_available():
        q = TorchStatevectorQNN(8, 6).cuda()
        print("cuda forward ok:", q(torch.rand(4, 8, device="cuda")).shape)
