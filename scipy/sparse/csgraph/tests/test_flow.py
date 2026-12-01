import numpy as np
from numpy.testing import assert_array_equal
import pytest

from scipy.sparse import csr_array, csc_array, csr_matrix
from scipy.sparse.csgraph import maximum_flow
from scipy.sparse.csgraph._flow import (
    _add_reverse_edges, _make_edge_pointers, _make_tails
)

methods = ['edmonds_karp', 'dinic']

def test_raises_on_dense_input():
    with pytest.raises(TypeError):
        graph = np.array([[0, 1], [0, 0]])
        maximum_flow(graph, 0, 1)
        maximum_flow(graph, 0, 1, method='edmonds_karp')


def test_raises_on_csc_input():
    with pytest.raises(TypeError):
        graph = csc_array([[0, 1], [0, 0]])
        maximum_flow(graph, 0, 1)
        maximum_flow(graph, 0, 1, method='edmonds_karp')


def test_raises_on_floating_point_input():
    with pytest.raises(ValueError):
        graph = csr_array([[0, 1.5], [0, 0]], dtype=np.float64)
        maximum_flow(graph, 0, 1)
        maximum_flow(graph, 0, 1, method='edmonds_karp')


def test_raises_on_non_square_input():
    with pytest.raises(ValueError):
        graph = csr_array([[0, 1, 2], [2, 1, 0]])
        maximum_flow(graph, 0, 1)


def test_raises_when_source_is_sink():
    with pytest.raises(ValueError):
        graph = csr_array([[0, 1], [0, 0]])
        maximum_flow(graph, 0, 0)
        maximum_flow(graph, 0, 0, method='edmonds_karp')


@pytest.mark.parametrize('method', methods)
@pytest.mark.parametrize('source', [-1, 2, 3])
def test_raises_when_source_is_out_of_bounds(source, method):
    with pytest.raises(ValueError):
        graph = csr_array([[0, 1], [0, 0]])
        maximum_flow(graph, source, 1, method=method)


@pytest.mark.parametrize('method', methods)
@pytest.mark.parametrize('sink', [-1, 2, 3])
def test_raises_when_sink_is_out_of_bounds(sink, method):
    with pytest.raises(ValueError):
        graph = csr_array([[0, 1], [0, 0]])
        maximum_flow(graph, 0, sink, method=method)


@pytest.mark.parametrize('method', methods)
def test_simple_graph(method):
    # This graph looks as follows:
    #     (0) --5--> (1)
    graph = csr_array([[0, 5], [0, 0]])
    res = maximum_flow(graph, 0, 1, method=method)
    assert res.flow_value == 5
    expected_flow = np.array([[0, 5], [-5, 0]])
    assert_array_equal(res.flow.toarray(), expected_flow)


@pytest.mark.filterwarnings("ignore:.*_matrix is being repl:DeprecationWarning")
@pytest.mark.parametrize('method', methods)
def test_return_type(method):
    graph = csr_array([[0, 5], [0, 0]])
    assert isinstance(maximum_flow(graph, 0, 1, method=method).flow, csr_array)
    graph = csr_matrix([[0, 5], [0, 0]])
    assert isinstance(maximum_flow(graph, 0, 1, method=method).flow, csr_matrix)


@pytest.mark.parametrize('method', methods)
def test_bottle_neck_graph(method):
    # This graph cannot use the full capacity between 0 and 1:
    #     (0) --5--> (1) --3--> (2)
    graph = csr_array([[0, 5, 0], [0, 0, 3], [0, 0, 0]])
    res = maximum_flow(graph, 0, 2, method=method)
    assert res.flow_value == 3
    expected_flow = np.array([[0, 3, 0], [-3, 0, 3], [0, -3, 0]])
    assert_array_equal(res.flow.toarray(), expected_flow)


@pytest.mark.parametrize('method', methods)
def test_backwards_flow(method):
    # This example causes backwards flow between vertices 3 and 4,
    # and so this test ensures that we handle that accordingly. See
    #     https://stackoverflow.com/q/38843963/5085211
    # for more information.
    graph = csr_array([[0, 10, 0, 0, 10, 0, 0, 0],
                       [0, 0, 10, 0, 0, 0, 0, 0],
                       [0, 0, 0, 10, 0, 0, 0, 0],
                       [0, 0, 0, 0, 0, 0, 0, 10],
                       [0, 0, 0, 10, 0, 10, 0, 0],
                       [0, 0, 0, 0, 0, 0, 10, 0],
                       [0, 0, 0, 0, 0, 0, 0, 10],
                       [0, 0, 0, 0, 0, 0, 0, 0]])
    res = maximum_flow(graph, 0, 7, method=method)
    assert res.flow_value == 20
    expected_flow = np.array([[0, 10, 0, 0, 10, 0, 0, 0],
                              [-10, 0, 10, 0, 0, 0, 0, 0],
                              [0, -10, 0, 10, 0, 0, 0, 0],
                              [0, 0, -10, 0, 0, 0, 0, 10],
                              [-10, 0, 0, 0, 0, 10, 0, 0],
                              [0, 0, 0, 0, -10, 0, 10, 0],
                              [0, 0, 0, 0, 0, -10, 0, 10],
                              [0, 0, 0, -10, 0, 0, -10, 0]])
    assert_array_equal(res.flow.toarray(), expected_flow)


@pytest.mark.parametrize('method', methods)
def test_example_from_clrs_chapter_26_1(method):
    # See page 659 in CLRS second edition, but note that the maximum flow
    # we find is slightly different than the one in CLRS; we push a flow of
    # 12 to v_1 instead of v_2.
    graph = csr_array([[0, 16, 13, 0, 0, 0],
                       [0, 0, 10, 12, 0, 0],
                       [0, 4, 0, 0, 14, 0],
                       [0, 0, 9, 0, 0, 20],
                       [0, 0, 0, 7, 0, 4],
                       [0, 0, 0, 0, 0, 0]])
    res = maximum_flow(graph, 0, 5, method=method)
    assert res.flow_value == 23
    expected_flow = np.array([[0, 12, 11, 0, 0, 0],
                              [-12, 0, 0, 12, 0, 0],
                              [-11, 0, 0, 0, 11, 0],
                              [0, -12, 0, 0, -7, 19],
                              [0, 0, -11, 7, 0, 4],
                              [0, 0, 0, -19, -4, 0]])
    assert_array_equal(res.flow.toarray(), expected_flow)


@pytest.mark.parametrize('method', methods)
def test_disconnected_graph(method):
    # This tests the following disconnected graph:
    #     (0) --5--> (1)    (2) --3--> (3)
    graph = csr_array([[0, 5, 0, 0],
                       [0, 0, 0, 0],
                       [0, 0, 9, 3],
                       [0, 0, 0, 0]])
    res = maximum_flow(graph, 0, 3, method=method)
    assert res.flow_value == 0
    expected_flow = np.zeros((4, 4), dtype=np.int32)
    assert_array_equal(res.flow.toarray(), expected_flow)


@pytest.mark.parametrize('method', methods)
def test_add_reverse_edges_large_graph(method):
    # Regression test for https://github.com/scipy/scipy/issues/14385
    n = 100_000
    indices = np.arange(1, n)
    indptr = np.array(list(range(n)) + [n - 1])
    data = np.ones(n - 1, dtype=np.int32)
    graph = csr_array((data, indices, indptr), shape=(n, n))
    res = maximum_flow(graph, 0, n - 1, method=method)
    assert res.flow_value == 1
    expected_flow = graph - graph.transpose()
    assert_array_equal(res.flow.data, expected_flow.data)
    assert_array_equal(res.flow.indices, expected_flow.indices)
    assert_array_equal(res.flow.indptr, expected_flow.indptr)


@pytest.mark.parametrize("a,b_data_expected", [
    ([[]], []),
    ([[0], [0]], []),
    ([[1, 0, 2], [0, 0, 0], [0, 3, 0]], [1, 2, 0, 0, 3]),
    ([[9, 8, 7], [4, 5, 6], [0, 0, 0]], [9, 8, 7, 4, 5, 6, 0, 0])])
def test_add_reverse_edges(a, b_data_expected):
    """Test that the reversal of the edges of the input graph works
    as expected.
    """
    a = csr_array(a, dtype=np.int32, shape=(len(a), len(a)))
    b = _add_reverse_edges(a)
    assert_array_equal(b.data, b_data_expected)


@pytest.mark.parametrize("a,expected", [
    ([[]], []),
    ([[0]], []),
    ([[1]], [0]),
    ([[0, 1], [10, 0]], [1, 0]),
    ([[1, 0, 2], [0, 0, 3], [4, 5, 0]], [0, 3, 4, 1, 2])
])
def test_make_edge_pointers(a, expected):
    a = csr_array(a, dtype=np.int32)
    rev_edge_ptr = _make_edge_pointers(a)
    assert_array_equal(rev_edge_ptr, expected)


@pytest.mark.parametrize("a,expected", [
    ([[]], []),
    ([[0]], []),
    ([[1]], [0]),
    ([[0, 1], [10, 0]], [0, 1]),
    ([[1, 0, 2], [0, 0, 3], [4, 5, 0]], [0, 0, 1, 2, 2])
])
def test_make_tails(a, expected):
    a = csr_array(a, dtype=np.int32)
    tails = _make_tails(a)
    assert_array_equal(tails, expected)


def _path_graph(c01, c12, dtype=np.int64):
    """Graph 0 -> 1 -> 2 with the given capacities."""
    data = np.array([c01, c12], dtype=dtype)
    return csr_array((data, [1, 2], [0, 1, 2, 2]), shape=(3, 3))


# Regression tests for https://github.com/scipy/scipy/issues/26888.
# maximum_flow stores capacities and residual capacities as int32. A residual
# capacity can become the sum of the two opposite arc capacities.


@pytest.mark.parametrize('method', methods)
@pytest.mark.parametrize('capacities,dtype,match', [
    ((5, -1), np.int64, "non-negative"),
    ((5, -1), np.int32, "non-negative"),
    ((2**31, 3), np.int64, "32-bit signed integer"),
    ((2**32 + 5, 7), np.int64, "32-bit signed integer"),
    ((np.uint32(2**31), np.uint32(3)), np.uint32, "32-bit signed integer"),
])
def test_raises_on_capacity_outside_int32(method, capacities, dtype, match):
    graph = _path_graph(*capacities, dtype=dtype)
    with pytest.raises(ValueError, match=match):
        maximum_flow(graph, 0, 2, method=method)


@pytest.mark.parametrize('method', methods)
def test_int32_max_capacity_with_smaller_bottleneck(method):
    cap = np.iinfo(np.int32).max
    res = maximum_flow(_path_graph(cap, 3), 0, 2, method=method)
    assert res.flow_value == 3
    assert res.flow_value.dtype == np.int64
    assert res.flow.dtype == np.int32


@pytest.mark.parametrize('method', methods)
def test_raises_on_opposite_arc_capacity_sum(method):
    cap = np.iinfo(np.int32).max
    arcs = [(0, 2), (2, 1), (1, 3), (0, 4), (4, 1), (1, 2), (2, 5), (5, 3)]
    rows, cols = zip(*arcs)
    graph = csr_array(
        (np.full(len(arcs), cap, dtype=np.int64), (rows, cols)),
        shape=(6, 6),
    )
    with pytest.raises(ValueError, match="opposite arcs"):
        maximum_flow(graph, 0, 3, method=method)


@pytest.mark.parametrize('method', methods)
def test_opposite_arc_sum_at_int32_limit(method):
    # 2**30 + (2**30 - 1) == 2**31 - 1, which still fits in int32.
    forward = 2**30
    backward = 2**30 - 1
    graph = csr_array(
        (np.array([forward, backward, forward], dtype=np.int64),
         ([0, 1, 1], [1, 0, 2])),
        shape=(3, 3),
    )
    res = maximum_flow(graph, 0, 2, method=method)
    assert res.flow_value == forward
    assert res.flow_value.dtype == np.int64


@pytest.mark.parametrize('method', methods)
def test_raises_when_opposite_arc_sum_exceeds_int32(method):
    cap = 2**30
    graph = csr_array(
        (np.array([cap, cap, 1], dtype=np.int64), ([0, 1, 1], [1, 0, 2])),
        shape=(3, 3),
    )
    with pytest.raises(ValueError, match="opposite arcs"):
        maximum_flow(graph, 0, 2, method=method)


@pytest.mark.parametrize('method', methods)
def test_raises_when_duplicate_capacities_sum_past_int32(method):
    half = 2**30
    graph = csr_array(
        (np.array([half, half, 1], dtype=np.int64),
         np.array([1, 1, 2]),
         np.array([0, 2, 3, 3])),
        shape=(3, 3),
    )
    with pytest.raises(ValueError, match="32-bit signed integer"):
        maximum_flow(graph, 0, 2, method=method)


@pytest.mark.parametrize('method', methods)
def test_explicit_zero_opposite_of_int32_max_capacity(method):
    cap = int(np.iinfo(np.int32).max)
    graph = csr_array(
        (np.array([cap, 0, 4], dtype=np.int64),
         np.array([1, 0, 2]),
         np.array([0, 1, 3, 3])),
        shape=(3, 3),
    )
    res = maximum_flow(graph, 0, 2, method=method)
    assert res.flow_value == 4
    assert res.flow.dtype == np.int32


@pytest.mark.parametrize('method', methods)
def test_flow_value_above_int32_when_edge_flows_fit(method):
    # Two disjoint paths. Each capacity fits in int32 and there is no
    # opposite arc, so the int32 residual updates stay exact. The net flow
    # does not fit in int32.
    cap = int(np.iinfo(np.int32).max)
    graph = csr_array(
        (np.full(4, cap, dtype=np.int64), ([0, 1, 0, 2], [1, 3, 2, 3])),
        shape=(4, 4),
    )
    res = maximum_flow(graph, 0, 3, method=method)
    assert res.flow_value == 2 * cap
    assert res.flow_value.dtype == np.int64
    assert res.flow.dtype == np.int32
    expected = np.array([
        [0, cap, cap, 0],
        [-cap, 0, 0, cap],
        [-cap, 0, 0, cap],
        [0, -cap, -cap, 0],
    ])
    assert_array_equal(res.flow.toarray(), expected)
