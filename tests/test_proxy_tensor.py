"""Tests for `ProxyTensor` symbolic graph tracing operations and error handling."""

from __future__ import annotations

import pytest
from ml_switcheroo_compiler.core.errors import TracingError
from ml_switcheroo_ir import IRNode

from zero_torch.tracing import ProxyTensor, _tracer


def test_proxy_tensor_ops() -> None:
    """Verifies `ProxyTensor` unary, binary, bitwise, indexing, and matmul tracing ops."""
    _tracer.start_tracing()
    pt = ProxyTensor(id="t1", shape=(2, 3), dtype="float32")
    ProxyTensor(id="t2", shape=(2, 3), dtype="float32")

    assert (-pt).shape == (2, 3)
    assert (+pt).shape == (2, 3)
    assert abs(pt).shape == (2, 3)
    assert (~pt).shape == (2, 3)

    assert (pt + 1).shape == (2, 3)
    assert (1 + pt).shape == (2, 3)
    assert (pt - 1).shape == (2, 3)
    assert (1 - pt).shape == (2, 3)
    assert (pt * 2).shape == (2, 3)
    assert (2 * pt).shape == (2, 3)
    assert (pt / 2).shape == (2, 3)
    assert (2 / pt).shape == (2, 3)
    assert (pt**2).shape == (2, 3)
    assert (pt // 2).shape == (2, 3)
    assert (2 // pt).shape == (2, 3)
    assert (pt % 2).shape == (2, 3)
    assert (2 % pt).shape == (2, 3)

    pt_int = ProxyTensor(id="ti1", shape=(2,), dtype="int32")
    assert (pt_int & 1).shape == (2,)
    assert (1 & pt_int).shape == (2,)
    assert (pt_int | 1).shape == (2,)
    assert (1 | pt_int).shape == (2,)
    assert (pt_int ^ 1).shape == (2,)
    assert (1 ^ pt_int).shape == (2,)
    assert (pt_int << 1).shape == (2,)
    assert (1 << pt_int).shape == (2,)
    assert (pt_int >> 1).shape == (2,)
    assert (1 >> pt_int).shape == (2,)

    assert pt[0].id != ""

    pt_mat2 = ProxyTensor(id="t3", shape=(3, 4), dtype="float32")
    assert (pt @ pt_mat2).shape == (2, 4)

    graph = _tracer.stop_tracing()
    assert graph is not None
    assert len(graph.nodes) >= 25


def test_proxy_tensor_errors() -> None:
    """Verifies `ProxyTensor` raises appropriate errors when tracing is inactive or types mismatch."""
    pt = ProxyTensor(id="t1", shape=(2, 3), dtype="float32")

    with pytest.raises(RecursionError):
        assert (pt + 1) is not None

    with pytest.raises(RecursionError):
        assert (-pt) is not None

    with pytest.raises(TracingError, match="Cannot perform Slice"):
        assert pt[0].id != ""

    with pytest.raises(TracingError, match="Cannot perform MatMul"):
        assert (pt @ pt).id != ""

    _tracer.start_tracing()
    with pytest.raises(ValueError, match="must be a ProxyTensor"):
        assert (pt @ 1).id != ""
    _tracer.stop_tracing()


def test_add_node_error() -> None:
    """Verifies `_tracer.add_node` is a no-op when `active_graph` is None."""
    _tracer.add_node(IRNode(id="x", op_type="Add", inputs=[]))
    assert _tracer.active_graph is None


def test_tracer_teardown_stops_active_tracing() -> None:
    """Leaves `_tracer.is_tracing` active so `conftest.switcheroo_config` teardown stops it."""
    _tracer.start_tracing()
    assert _tracer.is_tracing
