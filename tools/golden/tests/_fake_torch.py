"""Deterministic NumPy-backed fake PyTorch double for headless CPU testing of CUDA oracle paths."""

from __future__ import annotations

import builtins
import contextlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import ml_dtypes
import numpy as np
from safetensors import safe_open

from warp_golden.activations import _gelu_pytorch_tanh

_FLOAT32_DTYPE: np.dtype[Any] = np.dtype(np.float32)


def _unwrap(value: Any) -> Any:
    if isinstance(value, FakeTensor):
        return value.arr
    if isinstance(value, tuple):
        return tuple(_unwrap(item) for item in value)
    return value


class FakeTensor:
    """Minimal NumPy-backed tensor implementing the exact subset of torch.Tensor ops used by golden oracles."""

    __hash__ = None  # type: ignore[assignment]

    def __init__(self, arr: np.ndarray, *, device: str = "cuda") -> None:
        self.arr = np.asarray(arr)
        self.device = device

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(d) for d in self.arr.shape)

    @property
    def dtype(self) -> np.dtype[Any]:
        return self.arr.dtype

    @property
    def T(self) -> FakeTensor:  # noqa: N802
        return FakeTensor(self.arr.T, device=self.device)

    def float(self) -> FakeTensor:
        return FakeTensor(self.arr.astype(np.float32), device=self.device)

    def double(self) -> FakeTensor:
        return FakeTensor(self.arr.astype(np.float64), device=self.device)

    def to(self, target: Any) -> FakeTensor:
        if isinstance(target, str):
            return FakeTensor(self.arr.copy(), device=target)
        return FakeTensor(self.arr.astype(target), device=self.device)

    def contiguous(self) -> FakeTensor:
        return FakeTensor(np.ascontiguousarray(self.arr), device=self.device)

    def cpu(self) -> FakeTensor:
        return FakeTensor(self.arr, device="cpu")

    def numpy(self) -> np.ndarray:
        return self.arr

    def clone(self) -> FakeTensor:
        return FakeTensor(self.arr.copy(), device=self.device)

    def view(self, *args: Any) -> FakeTensor:
        if len(args) == 1 and isinstance(args[0], np.dtype):
            return FakeTensor(self.arr.view(args[0]), device=self.device)
        shape = args[0] if len(args) == 1 and isinstance(args[0], tuple) else args
        return FakeTensor(self.arr.reshape(shape), device=self.device)

    def reshape(self, *args: Any) -> FakeTensor:
        shape = args[0] if len(args) == 1 and isinstance(args[0], tuple) else args
        return FakeTensor(self.arr.reshape(shape), device=self.device)

    def item(self) -> Any:
        return self.arr.item()

    def pow(self, exponent: builtins.float) -> FakeTensor:
        return FakeTensor(np.power(self.arr, exponent), device=self.device)

    def mean(self, *, dim: int = -1, keepdim: bool = False) -> FakeTensor:
        res = np.mean(self.arr, axis=dim, keepdims=True) if keepdim else np.mean(self.arr, axis=dim, keepdims=False)
        return FakeTensor(np.asarray(res), device=self.device)

    def transpose(self, dim0: int, dim1: int) -> FakeTensor:
        return FakeTensor(np.swapaxes(self.arr, dim0, dim1), device=self.device)

    def repeat_interleave(self, repeats: int, *, dim: int = 0) -> FakeTensor:
        return FakeTensor(np.repeat(self.arr, repeats, axis=dim), device=self.device)

    def masked_fill_(self, mask: FakeTensor, value: builtins.float) -> FakeTensor:
        self.arr[np.broadcast_to(mask.arr, self.arr.shape)] = value
        return self

    def index_add_(self, dim: int, index: FakeTensor, source: FakeTensor) -> FakeTensor:
        if dim != 0:
            raise NotImplementedError(f"FakeTensor.index_add_ only supports dim=0, got {dim}")
        np.add.at(self.arr, index.arr, source.arr)
        return self

    def __getitem__(self, key: Any) -> FakeTensor:
        return FakeTensor(self.arr[_unwrap(key)], device=self.device)

    def __setitem__(self, key: Any, value: Any) -> None:
        self.arr[_unwrap(key)] = _unwrap(value)

    def __add__(self, other: Any) -> FakeTensor:
        return FakeTensor(self.arr + _unwrap(other), device=self.device)

    def __radd__(self, other: Any) -> FakeTensor:
        return FakeTensor(_unwrap(other) + self.arr, device=self.device)

    def __sub__(self, other: Any) -> FakeTensor:
        return FakeTensor(self.arr - _unwrap(other), device=self.device)

    def __mul__(self, other: Any) -> FakeTensor:
        return FakeTensor(self.arr * _unwrap(other), device=self.device)

    def __rmul__(self, other: Any) -> FakeTensor:
        return FakeTensor(_unwrap(other) * self.arr, device=self.device)

    def __truediv__(self, other: Any) -> FakeTensor:
        return FakeTensor(self.arr / _unwrap(other), device=self.device)

    def __rtruediv__(self, other: Any) -> FakeTensor:
        return FakeTensor(_unwrap(other) / self.arr, device=self.device)

    def __rpow__(self, other: Any) -> FakeTensor:
        return FakeTensor(np.power(_unwrap(other), self.arr), device=self.device)

    def __neg__(self) -> FakeTensor:
        return FakeTensor(-self.arr, device=self.device)

    def __invert__(self) -> FakeTensor:
        return FakeTensor(~self.arr, device=self.device)

    def __and__(self, other: Any) -> FakeTensor:
        return FakeTensor(self.arr & _unwrap(other), device=self.device)

    def __le__(self, other: Any) -> FakeTensor:
        return FakeTensor(self.arr <= _unwrap(other), device=self.device)

    def __lt__(self, other: Any) -> FakeTensor:
        return FakeTensor(self.arr < _unwrap(other), device=self.device)

    def __eq__(self, other: object) -> Any:
        return FakeTensor(self.arr == _unwrap(other), device=self.device)


class _FakeMatmulBackend:
    def __init__(self) -> None:
        self.allow_tf32 = True


class _FakeCudaBackend:
    def __init__(self) -> None:
        self.matmul = _FakeMatmulBackend()


class _FakeBackends:
    def __init__(self) -> None:
        self.cuda = _FakeCudaBackend()


class _FakeCudaModule:
    def __init__(self, *, available: bool = True) -> None:
        self._available = available
        self.empty_cache_calls = 0

    def is_available(self) -> bool:
        return self._available

    def empty_cache(self) -> None:
        self.empty_cache_calls += 1


class _FakeFunctional:
    def linear(self, x: FakeTensor, weight: FakeTensor) -> FakeTensor:
        return FakeTensor(np.matmul(x.arr, weight.arr.T), device=x.device)

    def gelu(self, x: FakeTensor, *, approximate: str = "none") -> FakeTensor:
        if approximate != "tanh":
            raise NotImplementedError(f"FakeFunctional.gelu only supports approximate='tanh', got {approximate!r}")
        return FakeTensor(_gelu_pytorch_tanh(x.arr), device=x.device)


class _FakeNN:
    def __init__(self) -> None:
        self.functional = _FakeFunctional()

    def Parameter(self, tensor: Any, *, requires_grad: bool = False) -> Any:  # noqa: N802
        _ = requires_grad
        return tensor


class FakeTorch:
    """Deterministic NumPy-backed stand-in for the torch module."""

    float32 = np.dtype(np.float32)
    float64 = np.dtype(np.float64)
    bfloat16 = np.dtype(ml_dtypes.bfloat16)
    uint16 = np.dtype(np.uint16)

    def __init__(self, *, cuda_available: bool = True) -> None:
        self.backends = _FakeBackends()
        self.cuda = _FakeCudaModule(available=cuda_available)
        self.nn = _FakeNN()

    def device(self, name: str) -> str:
        return name

    def inference_mode(self) -> contextlib.AbstractContextManager[None]:
        return contextlib.nullcontext()

    def from_numpy(self, arr: np.ndarray) -> FakeTensor:
        return FakeTensor(np.asarray(arr), device="cpu")

    def arange(self, *args: int, device: str = "cuda", dtype: np.dtype[Any] | None = None) -> FakeTensor:
        return FakeTensor(np.arange(*args, dtype=dtype), device=device)

    def empty(
        self,
        shape: tuple[int, ...],
        *,
        device: str = "cuda",
        dtype: np.dtype[Any] = _FLOAT32_DTYPE,
    ) -> FakeTensor:
        return FakeTensor(np.empty(shape, dtype=dtype), device=device)

    def empty_like(self, tensor: FakeTensor) -> FakeTensor:
        return FakeTensor(np.empty_like(tensor.arr), device=tensor.device)

    def zeros_like(self, tensor: FakeTensor) -> FakeTensor:
        return FakeTensor(np.zeros_like(tensor.arr), device=tensor.device)

    def rsqrt(self, tensor: FakeTensor) -> FakeTensor:
        return FakeTensor(1.0 / np.sqrt(tensor.arr), device=tensor.device)

    def cos(self, tensor: FakeTensor) -> FakeTensor:
        return FakeTensor(np.cos(tensor.arr), device=tensor.device)

    def sin(self, tensor: FakeTensor) -> FakeTensor:
        return FakeTensor(np.sin(tensor.arr), device=tensor.device)

    def tanh(self, tensor: FakeTensor) -> FakeTensor:
        return FakeTensor(np.tanh(tensor.arr), device=tensor.device)

    def matmul(self, lhs: FakeTensor, rhs: FakeTensor) -> FakeTensor:
        return FakeTensor(np.matmul(lhs.arr, rhs.arr), device=lhs.device)

    def softmax(self, tensor: FakeTensor, *, dim: int = -1) -> FakeTensor:
        shifted = tensor.arr - np.max(tensor.arr, axis=dim, keepdims=True)
        exps = np.exp(shifted)
        return FakeTensor(exps / np.sum(exps, axis=dim, keepdims=True), device=tensor.device)

    def einsum(self, equation: str, *operands: FakeTensor) -> FakeTensor:
        return FakeTensor(np.einsum(equation, *(op.arr for op in operands)), device=operands[0].device)

    def cat(self, tensors: tuple[FakeTensor, ...], *, dim: int = -1) -> FakeTensor:
        return FakeTensor(np.concatenate([t.arr for t in tensors], axis=dim), device=tensors[0].device)

    def where(self, condition: FakeTensor) -> tuple[FakeTensor, ...]:
        return tuple(FakeTensor(np.asarray(idx), device=condition.device) for idx in np.where(condition.arr))


class _FakePtSlice:
    def __init__(self, raw_slice: Any) -> None:
        self._slice = raw_slice

    def get_dtype(self) -> str:
        return str(self._slice.get_dtype())

    def get_shape(self) -> list[int]:
        return [int(d) for d in self._slice.get_shape()]

    def __getitem__(self, key: Any) -> FakeTensor:
        return FakeTensor(np.asarray(self._slice[key]), device="cpu")


class _FakePtShardReader:
    def __init__(self, reader: Any) -> None:
        self._reader = reader

    def keys(self) -> list[str]:
        raw_keys: list[str] = list(self._reader.keys())
        return raw_keys

    def get_slice(self, name: str) -> _FakePtSlice:
        return _FakePtSlice(self._reader.get_slice(name))

    def get_tensor(self, name: str) -> FakeTensor:
        return FakeTensor(np.asarray(self._reader.get_tensor(name)), device="cpu")


@contextlib.contextmanager
def fake_safe_open(
    path: str | Path,
    *,
    framework: str = "numpy",
    device: str = "cpu",
) -> Iterator[Any]:
    _ = device
    with safe_open(str(path), framework="numpy") as reader:
        if framework == "pt":
            yield _FakePtShardReader(reader)
        else:
            yield reader
