"""Functional qualification of optional source-wheel runtime features."""

from __future__ import annotations

from datetime import timedelta

import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.profiler import ProfilerActivity, profile


def check_libuv() -> dict:
    """Exercise the compiled server and a separate TCPStore client."""
    server = dist.TCPStore(
        "127.0.0.1",
        0,
        1,
        True,
        timeout=timedelta(seconds=10),
        wait_for_workers=False,
        use_libuv=True,
    )
    client = dist.TCPStore(
        "127.0.0.1",
        server.port,
        1,
        False,
        timeout=timedelta(seconds=10),
        use_libuv=True,
    )
    server.set("server-key", "source-wheel")
    client.set("client-key", "libuv")
    if not server.libuvBackend:
        raise AssertionError("TCPStore did not use its requested libuv backend")
    if (
        client.get("server-key") != b"source-wheel"
        or server.get("client-key") != b"libuv"
    ):
        raise AssertionError("TCPStore server/client exchange failed")
    return {"passed": True, "backend": "libuv", "exchanges": 2}


def check_attention(backend_name: str) -> dict:
    """Force a fused backend and compare BF16 forward/backward against math."""
    backend, expected_op = {
        "flash": (
            SDPBackend.FLASH_ATTENTION,
            "aten::_scaled_dot_product_flash_attention",
        ),
        "efficient": (
            SDPBackend.EFFICIENT_ATTENTION,
            "aten::_scaled_dot_product_efficient_attention",
        ),
    }[backend_name]
    device = torch.device("cuda", 0)
    generator = torch.Generator(device=device).manual_seed(814)
    inputs = [
        torch.randn(
            (2, 8, 256, 64), dtype=torch.bfloat16, device=device, generator=generator
        )
        for _ in range(3)
    ]

    def execute(selected: SDPBackend) -> tuple[torch.Tensor, list[torch.Tensor]]:
        values = [value.detach().clone().requires_grad_() for value in inputs]
        with sdpa_kernel(selected):
            output = F.scaled_dot_product_attention(
                *values, is_causal=True, dropout_p=0.0
            )
            output.float().square().mean().backward()
        return output.detach(), [value.grad.detach() for value in values]

    reference, reference_grads = execute(SDPBackend.MATH)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as capture:
        output, gradients = execute(backend)
        torch.cuda.synchronize(device)
    operators = {event.name for event in capture.events()}
    if expected_op not in operators:
        raise AssertionError(
            f"{backend_name} backend was not observed: missing {expected_op}"
        )
    errors = []
    for candidate, expected in zip(
        [output, *gradients], [reference, *reference_grads], strict=True
    ):
        if not torch.isfinite(candidate).all():
            raise AssertionError(
                f"{backend_name} produced a nonfinite output or gradient"
            )
        relative_l2 = float(
            torch.linalg.vector_norm(candidate.float() - expected.float())
            / torch.linalg.vector_norm(expected.float()).clamp_min(1e-12)
        )
        if relative_l2 > 0.02:
            raise AssertionError(
                f"{backend_name} relative L2 error {relative_l2} exceeds 0.02"
            )
        errors.append(relative_l2)
    kernels = sum(
        event.device_type == torch.autograd.DeviceType.CUDA
        for event in capture.events()
    )
    if not kernels:
        raise AssertionError(f"{backend_name} profiler recorded no CUDA kernels")
    return {
        "passed": True,
        "backend": backend_name,
        "dtype": "bfloat16",
        "shape": [2, 8, 256, 64],
        "causal": True,
        "relative_l2_output_q_k_v": errors,
        "observed_operator": expected_op,
        "cuda_kernels": kernels,
    }


def check_features(*, libuv: bool, attention_backends: list[str]) -> dict:
    result = {}
    if libuv:
        result["libuv"] = check_libuv()
    for backend in attention_backends:
        result[backend] = check_attention(backend)
    return result
