# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical layouts for the BF16 grouped GEMM backends."""

import pytest
import torch

from gemm.cutedsl.test_grouped_gemm_bf16_utils import make_grouped_gemm_bf16_problem
from gemm.cutedsl.test_grouped_gemm_dglu_bf16_utils import make_grouped_gemm_dglu_bf16_problem
from gemm.cutedsl.test_grouped_gemm_glu_bf16_utils import make_grouped_gemm_glu_bf16_problem
from gemm.cutedsl.test_grouped_gemm_wgrad_bf16_utils import make_grouped_gemm_wgrad_bf16_problem

pytestmark = pytest.mark.L0


@pytest.fixture(autouse=True)
def require_sm100():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100 is required")


def assert_same(name, actual, expected):
    assert torch.equal(actual.reshape(-1).view(torch.int16), expected.reshape(-1).view(torch.int16)), name


def glu_call(problem, canonical):
    import cudnn

    a, b, prob = problem["a"], problem["b"], problem["prob"]
    if canonical:
        a, b, prob = a.squeeze(-1), problem["b_reference"], prob.view(-1)
    return cudnn.grouped_gemm_glu_wrapper_sm100(
        a_tensor=a,
        sfa_tensor=None,
        padded_offsets=problem["offsets"],
        alpha_tensor=problem["alpha"],
        b_tensor=b,
        prob_tensor=prob,
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
        generate_c=True,
    )


def test_glu_canonical_matches_legacy():
    problem = make_grouped_gemm_glu_bf16_problem()
    m, n = problem["a"].shape[0], problem["n"]
    legacy = glu_call(problem, canonical=False)
    for _ in range(2):
        canonical = glu_call(problem, canonical=True)
        assert canonical["c_tensor"].shape == (m, n) and canonical["d_tensor"].shape == (m, n // 2)
        assert_same("c", canonical["c_tensor"], legacy["c_tensor"])
        assert_same("d", canonical["d_tensor"], legacy["d_tensor"])


def gemm_call(problem, layout, d_tensor=None):
    import cudnn

    a, b, prob = problem["a"], problem["b"], problem["prob"]
    b_major = "k"
    if layout != "legacy":
        a, b, prob = a.squeeze(-1), problem["b_storage"], prob.view(-1)
    if layout == "canonical_n":
        b, b_major = b.transpose(1, 2).contiguous(), "n"
    return cudnn.grouped_gemm_wrapper_sm100(
        a_tensor=a,
        padded_offsets=problem["offsets"],
        alpha_tensor=problem["alpha"],
        b_tensor=b,
        b_major=b_major,
        prob_tensor=prob,
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
        d_tensor=d_tensor,
        generate_c=True,
    )


@pytest.mark.parametrize("layout", ["canonical", "canonical_n"])
def test_gemm_canonical_matches_legacy(layout):
    problem = make_grouped_gemm_bf16_problem()
    m, n = problem["a"].shape[0], problem["n"]
    legacy = gemm_call(problem, "legacy")
    for _ in range(2):
        canonical = gemm_call(problem, layout)
        assert canonical["c_tensor"].shape == (m, n) and canonical["d_tensor"].shape == (m, n)
        assert_same("c", canonical["c_tensor"], legacy["c_tensor"])
        assert_same("d", canonical["d_tensor"], legacy["d_tensor"])
    d_out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    assert gemm_call(problem, layout, d_tensor=d_out)["d_tensor"] is d_out
    assert_same("caller d", d_out, legacy["d_tensor"])


def dglu_call(problem, layout):
    import cudnn

    a, b, c, prob = problem["a"], problem["b"], problem["c"], problem["prob"]
    dprob = torch.zeros_like(problem["dprob"])
    b_major = "k"
    if layout != "legacy":
        a, b, c, prob, dprob = a.squeeze(-1), problem["b_reference"], c.squeeze(-1), prob.view(-1), dprob.view(-1)
    if layout == "canonical_n":
        b, b_major = b.transpose(1, 2).contiguous(), "n"
    return cudnn.grouped_gemm_dglu_wrapper_sm100(
        a_tensor=a,
        c_tensor=c,
        sfa_tensor=None,
        padded_offsets=problem["offsets"],
        alpha_tensor=problem["alpha"],
        beta_tensor=problem["beta"],
        prob_tensor=prob,
        dprob_tensor=dprob,
        b_tensor=b,
        b_major=b_major,
        d_dtype=torch.bfloat16,
    )


@pytest.mark.parametrize("layout", ["canonical", "canonical_n"])
def test_dglu_canonical_matches_legacy(layout):
    problem = make_grouped_gemm_dglu_bf16_problem()
    m = problem["a"].shape[0]
    legacy = dglu_call(problem, "legacy")
    for _ in range(2):
        canonical = dglu_call(problem, layout)
        assert canonical["d_row_tensor"].shape == (m, 2 * problem["n"]) and canonical["dprob_tensor"].shape == (m,)
        assert_same("d_row", canonical["d_row_tensor"], legacy["d_row_tensor"])
        # dprob accumulates with atomic float adds; ordering differs between launches.
        torch.testing.assert_close(canonical["dprob_tensor"].reshape(-1), legacy["dprob_tensor"].reshape(-1), rtol=1e-4, atol=1e-4)


def wgrad_call(problem, layout):
    import cudnn

    return cudnn.grouped_gemm_wgrad_wrapper_sm100(
        a_tensor=problem["a"],
        b_tensor=problem["b"],
        sfa_tensor=None,
        sfb_tensor=None,
        offsets_tensor=problem["offsets"],
        output_mode="dense",
        acc_dtype=torch.float32,
        wgrad_dtype=problem["output_dtype"],
        mma_tiler_mn=(128, 128),
        cluster_shape_mn=(1, 1),
    )


@pytest.mark.parametrize(
    "make_problem,call",
    [
        (make_grouped_gemm_glu_bf16_problem, lambda problem, layout: glu_call(problem, layout == "canonical")),
        (make_grouped_gemm_bf16_problem, gemm_call),
        (make_grouped_gemm_dglu_bf16_problem, dglu_call),
        (make_grouped_gemm_wgrad_bf16_problem, wgrad_call),
    ],
    ids=["glu", "gemm", "dglu", "wgrad"],
)
@pytest.mark.parametrize("layout", ["legacy", "canonical"])
def test_execute_does_not_read_offsets_to_host(make_problem, call, layout):
    problem = make_problem()
    call(problem, layout)
    # A new offsets tensor of the same shape reuses the compiled kernel and must not be copied to the host.
    problem["offsets"] = problem["offsets"].clone()
    torch.cuda.set_sync_debug_mode("error")
    try:
        call(problem, layout)
    finally:
        torch.cuda.set_sync_debug_mode("default")


def test_class_api_rejects_layout_mismatch():
    import cudnn

    problem = make_grouped_gemm_bf16_problem()
    m, n = problem["a"].shape[0], problem["n"]
    a, prob = problem["a"].squeeze(-1), problem["prob"].view(-1)
    c, d = (torch.empty((m, n), dtype=torch.bfloat16, device="cuda") for _ in range(2))
    api = cudnn.GroupedGemmSm100(
        sample_a=a,
        sample_c=c,
        sample_d=d,
        sample_padded_offsets=problem["offsets"],
        sample_alpha=problem["alpha"],
        sample_b=problem["b_storage"],
        sample_prob=prob,
    )
    assert api.check_support()
    api.compile()
    kwargs = dict(c_tensor=c, d_tensor=d, padded_offsets=problem["offsets"], alpha_tensor=problem["alpha"], b_tensor=problem["b_storage"], prob_tensor=prob)
    api.execute(a_tensor=a, **kwargs)
    with pytest.raises(ValueError, match="layout mismatch"):
        api.execute(a_tensor=problem["a"], **kwargs)


BARRIER_PROBE = """
import collections
import json
import re
import sys

import cutlass.cute as cute
import torch
from cutlass.cute.runtime import from_dlpack, make_fake_stream

from cudnn.gemm.cutedsl.grouped.wgrad.moe_grouped_gemm_wgrad_wide import MoEGroupedGemmWgradWideBF16Kernel
from gemm.cutedsl.test_grouped_gemm_wgrad_bf16_utils import make_grouped_gemm_wgrad_bf16_problem

operation = sys.argv[1]
found = {"aligned": collections.Counter(), "unaligned": collections.Counter()}
compile_ = cute.compile


def count_barriers(*args, **kwargs):
    compiled = compile_(*args, **kwargs)
    # Only the GEMM kernel; the occupancy query compiles a probe kernel too.
    if hasattr(args[0], "threads_per_cta"):
        found["cta_threads"] = args[0].threads_per_cta
        for op, aligned, operands in re.findall(r"^\\s*(?:@!?%\\w+\\s+)?(bar|barrier)\\.(?:sync|arrive)(\\.aligned)?\\s+([^;]*);", compiled.__ptx__, re.M):
            found["aligned" if op == "bar" or aligned else "unaligned"][re.sub(r"\\s", "", operands)] += 1
    return compiled


cute.compile = count_barriers
if operation in ("wgrad_wide_counter", "wgrad_wide_counter_pdl"):
    # The wide kernel claiming from a caller's scheduler_counter, as launches that split one wgrad do.
    p = make_grouped_gemm_wgrad_bf16_problem(m=256, n=512)
    kernel = MoEGroupedGemmWgradWideBF16Kernel(expert_cnt=p["experts"], atomic_counter_claim=True, use_pdl=operation.endswith("_pdl"))
    workspace = torch.zeros(kernel.get_workspace_bytes(), dtype=torch.uint8, device="cuda")
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")

    def operand(tensor, align):
        return from_dlpack(tensor, assumed_align=align, enable_tvm_ffi=True)

    cute.compile(
        kernel,
        operand(p["a"], 16),
        operand(p["b"], 16),
        operand(p["output"], 16),
        operand(p["offsets"], 4),
        operand(workspace, 128),
        1,
        make_fake_stream(use_tvm_ffi_env_stream=False),
        None,
        operand(counter, 4),
        options="--enable-tvm-ffi",
    )
print(json.dumps(found))
"""

# Named barriers each kernel reaches only from warp-role branches: {barrier id: participating threads}.
ROLE_BARRIERS = {
    "wgrad_wide_counter": {1: 256, 2: 288},
    "wgrad_wide_counter_pdl": {1: 256, 2: 288},
}


@pytest.mark.parametrize("operation", ["wgrad_wide_counter", "wgrad_wide_counter_pdl"])
def test_warp_role_barriers_are_subset_barriers(operation, tmp_path):
    """A named barrier reached from a warp-role branch is the unaligned ``barrier.sync``; the aligned ``bar.sync``
    appears only for the whole CTA.

    Compiled in a fresh process, so no cache skips the compile."""
    import json
    import os
    import subprocess
    import sys

    env = dict(
        os.environ,
        CUDNN_FRONTEND_DISABLE_COMPILED_CACHE="1",
        CUTE_DSL_DISABLE_FILE_CACHING="1",
        CUTE_DSL_KEEP_PTX="1",
        CUTE_DSL_DUMP_DIR=str(tmp_path),
        PYTHONPATH=os.pathsep.join(sys.path),
    )
    proc = subprocess.run([sys.executable, "-c", BARRIER_PROBE, operation], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-4000:]
    found = json.loads(proc.stdout.strip().splitlines()[-1])
    cta_threads = found["cta_threads"]
    assert all(operands.split(",")[1:] in ([], [str(cta_threads)]) for operands in found["aligned"]), found
    unaligned = {int(barrier_id): int(threads) for barrier_id, threads in (operands.split(",") for operands in found["unaligned"])}
    assert unaligned == ROLE_BARRIERS[operation], found
