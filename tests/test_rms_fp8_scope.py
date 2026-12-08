from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from hcu_adapter import rms_fp8_scope as scope


def operands():
    return (torch.zeros((2, 8), dtype=torch.bfloat16), object(),
            torch.zeros((2, 8), dtype=torch.float8_e4m3fn), torch.ones((2, 1)))


def test_handoff_requires_a_call_and_exact_consumer_and_tensor():
    value, consumer, codes, scales = operands()
    with pytest.raises(RuntimeError, match='owned decoder'):
        scope.publish(value, consumer, codes, scales)
    with scope.attention_norm_scope():
        scope.publish(value, consumer, codes, scales)
        actual = scope.lookup(value, consumer)
        assert actual[0] is codes and actual[1] is scales
        assert scope.lookup(value.view_as(value), consumer) is None
        assert scope.lookup(value, object()) is None
    assert scope.lookup(value, consumer) is None


def test_nested_exception_restores_outer_scope():
    outer, inner = operands(), operands()
    with scope.attention_norm_scope():
        scope.publish(*outer)
        with pytest.raises(ValueError, match='probe'):
            with scope.attention_norm_scope():
                assert scope.lookup(outer[0], outer[1]) is None
                scope.publish(*inner)
                raise ValueError('probe')
        assert scope.lookup(outer[0], outer[1])[0] is outer[2]
        assert scope.lookup(inner[0], inner[1]) is None
    assert not scope.active()


@pytest.mark.parametrize('slot,replacement', [
    (0, torch.zeros((2, 8), dtype=torch.float32)),
    (2, torch.zeros((2, 8), dtype=torch.int8)),
    (2, torch.zeros((2, 7), dtype=torch.float8_e4m3fn)),
    (3, torch.zeros((2,))),
    (3, torch.zeros((2, 1), dtype=torch.bfloat16)),
])
def test_bad_metadata_cannot_replace_the_current_handoff(slot, replacement):
    valid = operands()
    invalid = list(valid)
    invalid[slot] = replacement
    with scope.attention_norm_scope():
        scope.publish(*valid)
        with pytest.raises(ValueError, match='metadata'):
            scope.publish(*invalid)
        assert scope.lookup(valid[0], valid[1])[0] is valid[2]


def test_thread_does_not_inherit_another_call():
    args = operands()
    with scope.attention_norm_scope():
        scope.publish(*args)
        with ThreadPoolExecutor(1) as pool:
            assert pool.submit(scope.lookup, args[0], args[1]).result() is None
        assert scope.lookup(args[0], args[1])[0] is args[2]
