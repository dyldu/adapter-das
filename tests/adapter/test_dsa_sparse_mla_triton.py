# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for the two sparse MQA entry points."""

import importlib.util
import inspect
import itertools
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from hcu_adapter.bridges._sglang import mla_kv
from hcu_adapter.infra import glm53_launch, hcu_env, registry
from sgl_kernel import compat
from sgl_kernel import dsa_sparse_mla_triton as dsa
from sgl_kernel.flash_attn import flash_attn_with_kvcache as paged
from sgl_kernel.flash_mla_sparse import flash_mla_sparse_fwd as sparse


class SparseMqaTest(unittest.TestCase):
    def setUp(self):
        self.q = torch.randn(2, 8, 512, dtype=torch.bfloat16)
        self.kv = torch.randn(4, 2, 1, 512, dtype=self.q.dtype)
        self.pt = torch.tensor([[-1, 2], [3, 1]], dtype=torch.int32)
        self.lens = torch.tensor([0, 3], dtype=torch.int32)
        self.args = {"q": None, "k_cache": None, "v_cache": self.kv, "qv": self.q,
                         "page_table": self.pt, "cache_seqlens": self.lens}
        glm53_launch._hcu_entry_point.cache_clear()
        self.addCleanup(glm53_launch._hcu_entry_point.cache_clear)

    def test_plugin_and_switch(self):
        self.assertEqual(hcu_env.REGISTRY["HCU_DSA_SPARSE_TRITON"]["default"], "1")
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(
            glm53_launch.metadata, "entry_points", return_value=[SimpleNamespace(name="hcu")]
        ) as discover, mock.patch.object(glm53_launch.importlib.util, "find_spec") as spec:
            self.assertFalse(dsa._enabled())
            self.assertFalse(dsa._enabled())
            os.environ["SGLANG_PLUGINS"] = ""
            self.assertFalse(dsa._enabled())
            os.environ["SGLANG_PLUGINS"] = "  "
            self.assertTrue(dsa._enabled())
            discover.assert_called_once_with(group="sglang.srt.plugins")
            os.environ["SGLANG_PLUGINS"] = "none"
            self.assertTrue(dsa._enabled())
            os.environ["HCU_FA_IMPL"] = "emu"
            self.assertFalse(dsa._enabled())
            del os.environ["HCU_FA_IMPL"]
            os.environ["SGLANG_PLUGINS"] = "other, hcu"
            self.assertFalse(dsa._enabled())
            spec.return_value = None
            self.assertTrue(dsa._enabled())
            os.environ["HCU_FA_IMPL"] = "emu"
            os.environ["HCU_DSA_SPARSE_TRITON"] = "force"
            self.assertTrue(dsa._enabled())
            os.environ["HCU_DSA_SPARSE_TRITON"] = "0"
            os.environ["SGLANG_PLUGINS"] = "none"
            self.assertFalse(dsa._enabled())

    def test_paged_routing(self):
        out = torch.empty_like(self.q)
        lse = torch.empty(2, 8)
        with mock.patch.object(dsa, "_available", return_value=True), mock.patch.object(
            dsa, "_launch", return_value=(out, lse)
        ) as launch, mock.patch("torch.zeros", side_effect=AssertionError("zero query")):
            self.assertIs(paged(**self.args, out=out, max_seqlen_q=1), out)
            self.assertIs(launch.call_args.kwargs["out"], out)
            self.assertEqual(launch.call_args.kwargs["page"], 2)
            self.args["qv"] = self.q[:, None]
            o, s = paged(**self.args, only_qv=True, cu_seqlens_q=torch.arange(3),
                         v_descale=torch.tensor([0.5]), return_softmax_lse=True)
            self.assertIs(s, lse)
            self.assertIs(o, out)
            self.assertEqual(launch.call_args.args[0].shape, self.q.shape)
            self.assertEqual(launch.call_args.kwargs["descale"].item(), 0.5)

    def test_forward_fa3_with_k_metadata_and_no_cache_write(self):
        cu_k = torch.tensor([0, 0, 3], dtype=torch.int32)
        cu_q = torch.arange(3, dtype=torch.int32)
        with mock.patch.object(dsa, "_available", return_value=True), mock.patch.object(
            dsa, "try_paged", wraps=dsa.try_paged
        ) as route, mock.patch.object(dsa, "_launch", return_value=(self.q, None)) as launch:
            for cap in (None, 0.0, -1.0):
                with self.subTest(cap=cap):
                    out = paged(
                        q=None, k_cache=None, v_cache=self.kv, k=None, v=None,
                        qv=self.q, only_qv=True, page_table=self.pt, cache_seqlens=self.lens,
                        cu_seqlens_q=cu_q, cu_seqlens_k_new=cu_k, max_seqlen_q=1,
                        softmax_scale=0.125, causal=True, softcap=cap,
                    )
                    self.assertIs(out, self.q)
                    route.assert_called_once_with(
                        self.q, self.kv, self.pt, self.lens, 0.125, None, cu_q, 1, None
                    )
                    launch.assert_called_once()
                    route.reset_mock()
                    launch.reset_mock()

    def test_unsupported_options_reach_emu(self):
        with mock.patch.object(dsa, "_available", return_value=True), mock.patch.object(
            dsa, "_launch", side_effect=AssertionError("unsupported layout")
        ):
            for opt in ({"window_size": (1, 0)}, {"softcap": 2}, {"max_seqlen_q": 2},
                        {"cu_seqlens_q": torch.tensor([0, 2, 2])}):
                self.assertEqual(paged(**self.args, **opt).shape, self.q.shape)
            for out in (self.q[:1].expand_as(self.q), self.q.as_strided(self.q.shape, (1, 512, 1))):
                self.assertIsNone(dsa.try_paged(self.q, self.kv, self.pt, self.lens, None,
                                                None, None, None, out))
            with mock.patch.object(torch.Tensor, "is_cuda", True), mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=True
            ), mock.patch("torch.equal", side_effect=AssertionError("host read")):
                self.assertIsNone(dsa.try_paged(self.q, self.kv, self.pt, self.lens, None, None,
                                                torch.arange(3), None, None))
                packed = torch.tensor([0, 0, 2])
                actual = paged(**self.args, cu_seqlens_q=packed, out=torch.empty_like(self.q[:, None]))
            expected = paged(**self.args, cu_seqlens_q=packed, max_seqlen_q=2)
            torch.testing.assert_close(actual[:, 0], expected)
            for key in ("sinks", "q_descale"):
                with self.assertRaises(NotImplementedError):
                    paged(**self.args, **{key: torch.ones(1)})
            for q, kv in ((self.q[..., :64], self.kv[..., :64]),
                          (self.q, self.kv.expand(-1, -1, 2, -1)),
                          (self.q[:, None].expand(-1, 2, -1, -1), self.kv)):
                self.assertIsNone(dsa.try_paged(q, kv, self.pt, self.lens, None, None,
                                                None, None, None))

    def test_sparse_routing(self):
        with mock.patch.object(dsa, "_available", return_value=True), mock.patch.object(
            dsa, "_launch", return_value=(self.q, self.lens)
        ) as launch:
            for width, dtype in ((512, torch.float16), (576, torch.bfloat16)):
                q = torch.empty(2, 8, width, dtype=dtype)
                kv = torch.empty(10, 1, width, dtype=dtype)
                for idx in (self.pt, self.pt[:, None]):
                    o, lse, aux = sparse(q, kv, idx, 0.1, 512, torch.ones(8), self.lens)
                    self.assertIs(o, self.q)
                    self.assertIs(lse, self.lens)
                    self.assertIsNone(aux)
                    self.assertEqual(launch.call_args.args[2].shape, (2, 2))
            self.assertEqual(launch.call_count, 4)
            self.assertIsNone(dsa.try_sparse(q, kv, self.pt, 0.1, 256, None, None))

    def test_paged_cpu_reference(self):
        # A negative page selects physical page zero. A zero length masks all.
        out = torch.empty_like(self.q)
        self.lens[0] = 2
        self.lens[1] = 0
        o, lse = paged(**self.args, out=out, softmax_scale=0.125, v_descale=0.5,
                       causal=True, return_softmax_lse=True)
        self.assertIs(o, out)
        v = self.kv[0, :, 0].float() * 0.5
        score = self.q[0].float() @ v.T * 0.125
        torch.testing.assert_close(o[0], (score.softmax(1) @ v).to(o.dtype))
        torch.testing.assert_close(lse[0], score.logsumexp(1))
        self.assertTrue(torch.isneginf(lse[1]).all())
        self.assertEqual(o[1].count_nonzero(), 0)
        capped, stats = paged(**self.args, softcap=2, softmax_scale=0.125, v_descale=0.5,
                              causal=True, return_softmax_lse=True)
        logits = 2 * torch.tanh(score / 2)
        torch.testing.assert_close(capped[0], (logits.softmax(1) @ v).to(o.dtype))
        torch.testing.assert_close(stats[0], logits.logsumexp(1))
        self.assertTrue(torch.isneginf(stats[1]).all())
        self.assertEqual(capped[1].count_nonzero(), 0)

    def test_sparse_cpu_reference(self):
        q = torch.zeros(2, 8, 576, dtype=torch.float16)
        kv = torch.zeros(4, 1, 576, dtype=q.dtype)
        kv[:, 0, 0] = torch.arange(4)
        kv[:, 0, 512] = torch.arange(4)
        q[..., 512] = 1
        sink = torch.arange(8).float() / 8
        idx = torch.tensor([[1, -1, 3], [3, 1, 0]])
        o, lse, aux = sparse(q, kv, idx[:, None], 0.5, 512, sink, torch.tensor([3, 2]))
        logits = torch.stack((torch.full_like(sink, 0.5), torch.full_like(sink, 1.5), sink), 1)
        expected = logits.softmax(1) @ torch.tensor([1., 3., 0.])
        torch.testing.assert_close(o[:, :, 0], expected.half().expand(2, 8))
        torch.testing.assert_close(lse, logits.logsumexp(1).expand(2, 8))
        self.assertEqual(o[:, :, 1:].count_nonzero(), 0)
        self.assertIsNone(aux)
        empty, stats, _ = sparse(q[:0], kv, idx[:0], 0.5, 512, sink)
        self.assertEqual((empty.shape, stats.shape), ((0, 8, 512), (0, 8)))
        kv[0] = torch.nan
        invalid = torch.tensor([[-1, 4, 2**40], [0, 1, 2]])
        for pool in (kv, kv[:0]):
            for bias in (None, sink, torch.full_like(sink, -torch.inf)):
                o, lse, _ = sparse(q, pool, invalid, 0.5, 512, bias, torch.tensor([3, 0]))
                self.assertEqual(o.count_nonzero(), 0)
                ref = torch.full_like(sink, -torch.inf) if bias is None else bias
                torch.testing.assert_close(lse, ref.expand(2, 8))


class _Pointer:
    """Element offsets for the kernel's masked CPU loads and stores."""

    def __init__(self, data, offset=0):
        self.data = data
        self.offset = offset

    def __add__(self, offset):
        return _Pointer(self.data, self.offset + offset)

    def __getitem__(self, key):
        return _Pointer(self.data, self.offset[key])

    def load(self, mask=None, other=None):
        if mask is None:
            return self.data[self.offset]
        return torch.where(mask, self.data[torch.where(mask, self.offset, 0)], other)

    def store(self, value, mask):
        mask = mask.expand_as(self.offset)
        values = torch.as_tensor(value, dtype=self.data.dtype).expand_as(self.offset)
        self.data[self.offset[mask]] = values[mask]


class _CpuKernel:
    """Run the actual kernel bodies, including their loops and pointer arithmetic."""

    def __init__(self, fn, tl, options):
        self.fn, self.tl, self.options = fn, tl, options

    def __getitem__(self, grid):
        self.grid = grid
        return self.run

    def run(self, *args, num_warps, num_stages, **kwargs):
        self.config = (num_warps, num_stages, kwargs)
        self.args = inspect.signature(self.fn).bind(*args, **kwargs).arguments
        if "Table" in self.args:
            # Make any missing stores or accidental reads of empty splits visible.
            self.args["PartAcc"].fill_(float("nan"))
            self.args["PartLSE"].fill_(float("nan"))
        inputs = self.args.copy()
        for name, x in self.args.items():
            if torch.is_tensor(x):
                size = x.untyped_storage().nbytes() // x.element_size() - x.storage_offset()
                inputs[name] = _Pointer(x.as_strided((size,), (1,)))
            elif self.fn.__annotations__.get(name) == torch.int64:
                inputs[name] = torch.tensor(x, dtype=torch.int64)
        for pid in itertools.product(*map(range, self.grid)):
            self.tl.program_id = lambda axis, pid=pid: torch.tensor(pid[axis])
            self.fn(**inputs)


def _cpu_module():
    # Only replace the Triton primitives. Partition, online softmax, merge and
    # sink handling come from the production module, even without Triton installed.
    def dot(a, b, acc, *, input_precision):
        if input_precision != "ieee" or a.dtype != b.dtype or a.dtype != torch.float32:
            raise AssertionError("expected IEEE FP32 dot")
        return torch.addmm(acc, a, b)

    tl = SimpleNamespace(
        constexpr=object, int64=torch.int64, float32=torch.float32,
        load=_Pointer.load, store=_Pointer.store, arange=torch.arange,
        range=lambda *args, **kw: range(*args), where=torch.where, trans=torch.t,
        full=lambda shape, x, dtype: torch.full(shape, x, dtype=dtype),
        zeros=lambda shape, dtype: torch.zeros(shape, dtype=dtype),
        dot=dot, max=torch.amax, maximum=torch.maximum, sum=torch.sum, exp=torch.exp, log=torch.log,
    )

    def jit(fn=None, **options):
        return fn if fn is not None else lambda f: _CpuKernel(f, tl, options)

    triton = SimpleNamespace(language=tl, jit=jit, cdiv=lambda x, y: (x + y - 1) // y)
    spec = importlib.util.spec_from_file_location("sgl_kernel._cpu_dsa", dsa.__file__)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {"triton": triton, "triton.language": tl}), \
            mock.patch.object(compat, "HAS_TRITON", True):
        spec.loader.exec_module(module)
    return module


def _dense(q, kv, ids, scale, sink=None):
    """Independent, unpartitioned FP32 reference. A sink adds one zero value."""
    keys = kv[ids[(ids >= 0) & (ids < len(kv))]]
    values = keys[:, :512]
    scores = q.float() @ keys.T * scale
    if not keys.numel():
        empty_lse = torch.full((len(q),), -torch.inf) if sink is None else sink
        return torch.zeros(len(q), 512), empty_lse
    if sink is not None:
        scores = torch.cat((scores, sink[:, None]), dim=1)
        values = torch.cat((values, torch.zeros(1, 512)))
    return scores.softmax(1) @ values, scores.logsumexp(1)


class FixedSplitTest(unittest.TestCase):
    def setUp(self):
        self.op = _cpu_module()
        self.stage = self.op._dsa_sparse_mqa_kernel
        self.merge = self.op._dsa_sparse_mqa_merge_kernel
        device = mock.patch.object(torch.cuda, "device")
        device.start()
        self.addCleanup(device.stop)

    def test_sglang_sparse_binding_and_statistics(self):
        def original(*args, use_legacy):
            return "upstream", args[4], use_legacy

        interface = SimpleNamespace(flash_mla_sparse_fwd=original)
        pool = SimpleNamespace(_write_mla_kv_buffer=lambda: None)
        modules = {
            "sglang.kernels.ops.attention.flash_mla_interface": interface,
            "sglang.srt.mem_cache.memory_pool": SimpleNamespace(MLATokenToKVPool=pool),
        }
        with (
            mock.patch.dict(sys.modules, modules),
            mock.patch.dict(os.environ, {"SGLANG_PLUGINS": "none"}, clear=True),
            mock.patch.dict(registry._RECORDS, clear=True),
            mock.patch.dict(registry._BOUND, clear=True),
            mock.patch.object(torch.version, "hip", "cpu-test"),
            mock.patch.object(dsa, "_available", return_value=True),
            mock.patch.object(dsa, "_launch", self.op._launch),
        ):
            with mock.patch.object(mla_kv, "hcu_plugin_active", return_value=True):
                mla_kv.install()
                self.assertIs(interface.flash_mla_sparse_fwd, original)
            with mock.patch.dict(os.environ, {"HCU_DSA_SPARSE_TRITON": "0"}):
                mla_kv.install()
                self.assertIs(interface.flash_mla_sparse_fwd, original)
            mla_kv.install()
            from sglang.kernels.ops.attention.flash_mla_interface import (
                flash_mla_sparse_fwd,
            )

            self.assertIsNot(flash_mla_sparse_fwd, original)
            q = torch.zeros(2, 3, 576, dtype=torch.bfloat16)
            q[..., 512] = 1
            kv = torch.ones(3, 1, 576, dtype=q.dtype)
            kv[:, 0, 512] = torch.tensor([1, 3, 10])
            indices = torch.full((2, 1, 66), -1, dtype=torch.int32)
            indices[:, 0, 0] = 0
            indices[:, 0, 64:] = torch.tensor([1, 2])
            lengths = torch.tensor([65, 0])
            sink = torch.tensor([2., -torch.inf, torch.inf])
            logits = torch.tensor([0.5, 1.5])
            for legacy in (True, False):
                options = {} if legacy else {"use_legacy": False}
                out, maximum, lse = flash_mla_sparse_fwd(
                    q=q, kv=kv, indices=indices, sm_scale=0.5, attn_sink=sink,
                    topk_length=lengths, **options,
                )
                units = torch.log(torch.tensor(2.)) if legacy else 1.
                torch.testing.assert_close(maximum[0], (logits.max() / units).expand(3))
                torch.testing.assert_close(lse[0], (logits.logsumexp(0) / units).expand(3))
                self.assertTrue(torch.isneginf(maximum[1]).all() and torch.isneginf(lse[1]).all())
                expected = torch.sigmoid(logits.logsumexp(0) - sink)
                torch.testing.assert_close(out[0], expected[:, None].expand(3, 512).bfloat16())
                self.assertEqual(out[1].count_nonzero(), 0)
                fallback = flash_mla_sparse_fwd(q, kv, indices, 0.5, 256, **options)
                self.assertEqual(fallback, ("upstream", 256, legacy))

    def test_paged_strided_4d_out_preserves_neighbor_rows(self):
        q = torch.zeros(2, 1, 3, 512, dtype=torch.bfloat16)
        kv = torch.ones(2, 1, 1, 512, dtype=q.dtype)
        kv[1].fill_(2)
        buf = torch.full((4, 1, 3, 512), -9, dtype=q.dtype)
        out = buf[::2]
        with mock.patch.object(self.op, "_available", return_value=True):
            got, _ = self.op.try_paged(q, kv, torch.tensor([[0], [1]]), torch.tensor([1, 1]),
                                       None, None, None, 1, out)
        self.assertIs(got, out)
        torch.testing.assert_close(out, kv.expand_as(q))
        self.assertTrue((buf[1::2] == -9).all())

    def test_launch_contract(self):
        q = torch.zeros(2, 17, 512, dtype=torch.bfloat16)
        kv = torch.zeros(2, 64, 1, 512, dtype=q.dtype)
        table = torch.zeros(2, 9, dtype=torch.int32)[:, 1::2]
        lengths = torch.tensor([1, 0, -1, 0], dtype=torch.int32)[::2]
        out = torch.empty(2, 1, 17, 513, dtype=q.dtype)[..., :512]
        with mock.patch.object(torch.Tensor, "item", side_effect=AssertionError("host read")):
            o, lse = self.op._launch(q, kv, table, lengths, 0.1, page=64, descale=0.5, out=out)
        self.assertIs(o, out)
        self.assertEqual(self.stage.grid, (2, 2, 16))
        self.assertEqual(self.merge.grid, (2, 2))
        meta = {"H": 17, "BLOCK_H": 16, "BLOCK_N": 64, "KV_SPLITS": 16}
        self.assertEqual(self.stage.config, (4, 1, dict(meta, D=512, PAGE=64)))
        self.assertEqual(self.merge.config, (4, 1, meta))
        for kernel, unspecialized, strides in (
            (self.stage, {"pool_size", "limit", "si", "sj", "sl"}, {"sq", "sh", "sp", "st"}),
            (self.merge, {"limit", "sl"}, {"so", "soh"}),
        ):
            self.assertEqual(kernel.args["limit"], 256)
            self.assertEqual(kernel.args["sl"], 2)
            self.assertTrue(unspecialized.issubset(kernel.options["do_not_specialize"]))
            self.assertTrue(unspecialized.issubset(kernel.options["do_not_specialize_on_alignment"]))
            self.assertTrue(strides.isdisjoint(kernel.options["do_not_specialize"]))
            self.assertTrue(strides.isdisjoint(kernel.options["do_not_specialize_on_alignment"]))
            for name in unspecialized | strides:
                self.assertEqual(kernel.fn.__annotations__[name], torch.int64)
        self.assertEqual((self.stage.args["si"], self.stage.args["sj"]), table.stride())
        self.assertEqual(self.stage.args["v_scale"], 0.5)
        self.assertIs(self.merge.args["LSE"], lse)
        for name, shape in (("PartAcc", (2, 16, 17, 512)), ("PartLSE", (2, 16, 17))):
            buf = self.stage.args[name]
            self.assertIs(buf, self.merge.args[name])
            self.assertEqual((buf.shape, buf.dtype, buf.device), (shape, torch.float32, q.device))
        self.assertTrue(torch.isneginf(lse[1]).all())
        self.assertEqual(o.count_nonzero(), 0)

        # Force an uneven final batch and reuse the same partials. Preserve
        # non-contiguous input/output strides and both FP32 and BF16 bits.
        q = torch.randn(5, 3, 512, dtype=torch.bfloat16)
        kv = torch.randn(3, 2, 1, 512, dtype=q.dtype)
        table = torch.arange(10, dtype=torch.int32).reshape(5, 2) % 3
        lengths = torch.tensor([[1, 0], [2, 0], [4, 0], [0, 0], [3, 0]])[:, 0]
        ref, stats = self.op._launch(q, kv, table, lengths, 0.1, page=2)
        buf = torch.full((5, 2, 3, 515), -7.0, dtype=q.dtype)
        out = buf[:, :1, :, :512]
        with mock.patch.object(self.op, "_WORKSPACE_FLOATS", 2 * 16 * 3 * 513):
            self.assertIsNone(self.op._launch(q, kv, table, lengths, 0.1, page=2, out=q))
            got, lse = self.op._launch(q, kv, table, lengths, 0.1, page=2, out=out)
        self.assertIs(got, out)
        self.assertTrue((buf[:, 1] == -7.0).all())
        self.assertEqual(self.stage.args["PartAcc"].shape[0], 2)
        self.assertEqual(self.stage.grid, (1, 1, 16))
        self.assertTrue(torch.equal(got[:, 0].view(torch.int16), ref.view(torch.int16)))
        self.assertTrue(torch.equal(lse.view(torch.int32), stats.view(torch.int32)))

    def test_flat_without_lengths_and_clamped_capacity(self):
        q = torch.zeros(2, 8, 512, dtype=torch.float16)
        kv = torch.ones(3, 1, 512, dtype=q.dtype)
        table = torch.tensor([[1, 2, -1], [-1, 3, 4]])
        for lengths in (None, torch.tensor([999, 3])):
            out, lse = self.op._launch(q, kv, table, lengths, 0.1)
            self.assertEqual(self.merge.args["limit"], 3)
            torch.testing.assert_close(lse[0], torch.full((8,), 2.0).log())
            self.assertTrue(torch.isneginf(lse[1]).all())
            self.assertTrue((out[0] == 1).all())
            self.assertEqual(out[1].count_nonzero(), 0)

    def test_flat_padding_without_topk_length(self):
        # Without lengths, widening the table changes hi. Extra -1 blocks in
        # both previously active and newly active splits must be neutral.
        gen = torch.Generator().manual_seed(114)
        q = torch.randn(2, 8, 512, generator=gen).bfloat16()
        kv = torch.randn(128, 1, 512, generator=gen).bfloat16()
        table = torch.randint(128, (2, 2051), generator=gen, dtype=torch.int32)
        table[1, 114:] = -1
        sink = torch.linspace(0, 6, 8)
        narrow = self.op._launch(q[1:], kv, table[1:, :114].clone(), None, 0.04, sink=sink)
        mixed = self.op._launch(q, kv, table, None, 0.04, sink=sink)
        for short, wide in zip(narrow, mixed):
            self.assertTrue(torch.equal(short[0].view(torch.uint8), wide[1].view(torch.uint8)))

    @staticmethod
    def _specialization_key(kernel):
        no_spec = set(kernel.options.get("do_not_specialize", ()))
        no_align = set(kernel.options.get("do_not_specialize_on_alignment", ()))
        ann = kernel.fn.__annotations__
        constexpr = kernel.tl.constexpr
        entries = []
        for name, val in kernel.args.items():
            if ann.get(name) is constexpr:
                entries.append((name, "constexpr", val))
            elif isinstance(val, int) and not isinstance(val, bool):
                if name in no_spec:
                    entries.append((name, "i", None))
                else:
                    div16 = None if name in no_align else (val % 16 == 0)
                    entries.append((name, "i", val == 1, div16))
        return (kernel.config[0], kernel.config[1], tuple(entries))

    def test_transposed_qv_variable_rows_share_specialization_and_bits(self):
        gen = torch.Generator().manual_seed(358)
        signatures = set()
        for rows, pool, width in ((1, 1, 1), (7, 17, 17), (16, 128, 32)):
            qv = torch.randn(8, rows, 512, generator=gen, dtype=torch.bfloat16).transpose(0, 1)
            out = torch.empty(8, rows, 512, dtype=qv.dtype).transpose(0, 1)
            self.assertEqual(qv.stride(), (512, rows * 512, 1))
            self.assertEqual(out.stride(), (512, rows * 512, 1))
            kv = torch.randn(pool, 1, 512, generator=gen, dtype=qv.dtype)
            table = torch.randint(-1, pool, (rows, width), generator=gen, dtype=torch.int32)
            lengths = torch.randint(0, width + 1, (rows,), generator=gen, dtype=torch.int32)
            sink = torch.linspace(-1.0, 2.0, 8)
            got, got_lse = self.op._launch(qv, kv, table, lengths, 512 ** -0.5, sink=sink, out=out)
            signatures.add((
                self._specialization_key(self.stage),
                self._specialization_key(self.merge),
            ))
            ref, ref_lse = self.op._launch(qv.contiguous(), kv, table, lengths, 512 ** -0.5, sink=sink)
            self.assertTrue(torch.equal(got.contiguous().view(torch.int16), ref.view(torch.int16)))
            self.assertTrue(torch.equal(got_lse.view(torch.int32), ref_lse.view(torch.int32)))
        self.assertEqual(len(signatures), 1)

    def test_interleaved_partials_and_batch_width_invariance(self):
        for page in (0, 1, 64, 256):
            with self.subTest(page=page):
                self._check_layout(page)

    def _check_layout(self, page):
        gen = torch.Generator().manual_seed(53)
        lengths = [0, 1, 63, 64, 114, 512, 2048, 114]
        unit = page or 1
        dim = 512 if page else 576
        scale = dim ** -0.5
        q = torch.randn(8, 8, dim, generator=gen).half()
        kv = torch.randn(2048, 1, dim, generator=gen).half()
        table = torch.randint(2048 // unit, (8, 2048 // unit + 3), generator=gen, dtype=torch.int32)
        table[:, 1::13] = -1
        table[-1] = 2048 // unit  # All invalid, even though two splits have work.
        sink = None
        if page:
            kv = kv.view(-1, page, 1, dim)
            table[1, 0] = -1  # A negative page selects page zero.
            kwargs = {"page": page, "descale": torch.tensor([0.625])}
        else:
            sink = torch.linspace(-2, 8, 8)
            sink[0] = -torch.inf
            table[6, :64] = -1  # Split zero must recover on its second block.
            table[6, 64:128] = table[6, 1088:1152] = -1  # Entire split masked.
            kwargs = {"sink": sink}

        def run(rows, width):
            lens = torch.tensor([lengths[r] for r in rows], dtype=torch.int32)
            return self.op._launch(q[rows], kv, table[rows, :width].contiguous(), lens, scale, **kwargs)

        width = table.shape[1]
        out, lse = run(list(range(8)), width)
        partial = self.stage.args["PartAcc"]
        partial_lse = self.stage.args["PartLSE"]
        values = kv.view(-1, dim).float() * (0.625 if page else 1.0)
        for row, hi in enumerate(lengths):
            pos = torch.arange(hi)
            ids = table[row, pos // unit].long()
            if page:
                ids = ids.clamp_min(0) * unit + pos % unit
            expected, real_lse = _dense(q[row], values, ids, scale, sink)
            torch.testing.assert_close(out[row].float(), expected, rtol=5e-4, atol=5e-6)
            torch.testing.assert_close(lse[row], real_lse, rtol=1e-6, atol=5e-6)
            for split in range(16):
                selected = ids[(pos // 64) % 16 == split]
                if not selected.numel():
                    self.assertTrue(torch.isnan(partial[row, split]).all())
                    self.assertTrue(torch.isneginf(partial_lse[row, split]).all())
                    continue
                o, s = _dense(q[row], values, selected, scale)
                torch.testing.assert_close(partial[row, split], o, rtol=1e-5, atol=5e-6)
                torch.testing.assert_close(partial_lse[row, split], s, rtol=1e-6, atol=5e-6)

            narrow = (hi + unit - 1) // unit
            for rows, w in (([row], narrow), ([row], width), ([(row + 1) % 8, row], width)):
                actual, actual_lse = run(rows, w)
                self.assertEqual((actual[-1] - out[row]).abs().max().item(), 0.0)
                self.assertTrue(torch.equal(actual[-1].view(torch.int16), out[row].view(torch.int16)))
                self.assertTrue(torch.equal(actual_lse[-1].view(torch.int32), lse[row].view(torch.int32)))
