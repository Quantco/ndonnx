# Copyright (c) QuantCo 2023-2026
# SPDX-License-Identifier: BSD-3-Clause


import numpy as np
import pytest

import ndonnx as ndx
import ndonnx.extensions as nda

from .utils import assert_array_equal, run


@pytest.mark.parametrize(
    "side",
    [
        "left",
        "right",
    ],
)
def test_searchsorted(side):
    a_val = [0, 1, 2, 5, 5, 6, 10, 15]
    b_val = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 10, 15, 20, 20]
    c_val = np.searchsorted(a_val, b_val, side)

    a = ndx.asarray(a_val, dtype=ndx.int64)
    b = ndx.asarray(b_val, dtype=ndx.int64)
    c = ndx.searchsorted(a, b, side=side)
    assert_array_equal(c_val, c.unwrap_numpy())


@pytest.mark.skip(reason="TODO: onnxruntime")
@pytest.mark.parametrize(
    "side",
    [
        "left",
        "right",
    ],
)
def test_searchsorted_nans(side):
    a_val = np.array([0, 1, 2, 5, 5, 6, 10, 15, np.nan])
    b_val = np.array([0, 1, 2, np.nan, np.nan])
    c_val = np.searchsorted(a_val, b_val, side)

    a = ndx.argument(shape=(len(a_val),), dtype=ndx.float64)
    b = ndx.argument(shape=(len(b_val),), dtype=ndx.float64)
    c = ndx.searchsorted(a, b, side=side)

    model = ndx.build({"a": a, "b": b}, {"c": c})

    assert_array_equal(c_val, run(model, dict(a=a_val, b=b_val))["c"])


def test_searchsorted_raises():
    with pytest.raises(TypeError):
        a = ndx.argument(shape=(), dtype=ndx.int64)
        b = ndx.argument(shape=(), dtype=ndx.float64)

        ndx.searchsorted(a, b)

    with pytest.raises(ValueError):
        a = ndx.argument(shape=(3,), dtype=ndx.int64)
        b = ndx.argument(shape=(3,), dtype=ndx.int64)

        ndx.searchsorted(a, b, side="middle")  # type: ignore[arg-type]


def test_static_map_lazy():
    a = ndx.argument(shape=(3,), dtype=ndx.int64)
    b = nda.static_map(a, {1: 2, 2: 3})
    model = ndx.build({"a": a}, {"b": b})
    assert_array_equal(
        np.asarray([0, 2, 3]), run(model, {"a": np.array([0, 1, 2])})["b"]
    )

    # nans are mapped by static_map
    a = ndx.argument(shape=("N",), dtype=ndx.float64)
    b = nda.static_map(a, {1.0: 2, np.nan: 3, 3.0: 42}, default=-1)

    model = ndx.build({"a": a}, {"b": b})
    assert_array_equal(
        np.asarray([-1, -1, 42, 3]),
        run(model, {"a": np.array([0.0, 2.0, 3.0, np.nan])})["b"],
    )


@pytest.mark.parametrize(
    "x, mapping, default, expected",
    [
        (
            ndx.asarray(["hello", "world", "!"]),
            {"hello": "hi", "world": "earth"},
            None,
            ["hi", "earth", "MISSING"],
        ),
        (
            ndx.asarray(["hello", "world", "!"]),
            {"hello": "hi", "world": "earth"},
            "DIFFERENT",
            ["hi", "earth", "DIFFERENT"],
        ),
        (ndx.asarray([0, 1, 2], dtype=ndx.int64), {0: -1, 1: -2}, None, [-1, -2, 0]),
        (ndx.asarray([0, 1, 2], dtype=ndx.int64), {0: -1, 1: -2}, 42, [-1, -2, 42]),
        (
            ndx.asarray([[0], [1], [2]], dtype=ndx.int64),
            {0: -1, 1: -2},
            42,
            [[-1], [-2], [42]],
        ),
        (
            ndx.asarray([[0], [1], [2]], dtype=ndx.int32),
            {0: -1, 1: -2},
            42,
            [[-1], [-2], [42]],
        ),
        (
            ndx.asarray([[0], [1], [2]], dtype=ndx.int8),
            {0: -1, 1: -2},
            42,
            [[-1], [-2], [42]],
        ),
        (
            ndx.asarray([[0], [1], [2]], dtype=ndx.uint8),
            {0: -1, 1: -2},
            42,
            [[-1], [-2], [42]],
        ),
        (
            ndx.asarray([[0], [1], [np.nan]], dtype=ndx.float32),
            {0: -1, 1: -2, np.nan: 3.142},
            42,
            [[-1], [-2], [3.142]],
        ),
        (
            ndx.asarray([[True], [True], [False]], dtype=ndx.bool),
            {True: 1, False: 0},
            True,
            [[1], [1], [0]],
        ),
    ],
)
def test_static_map(x, mapping, default, expected):
    actual = nda.static_map(x, mapping, default=default)
    assert_array_equal(actual.unwrap_numpy(), expected)


@pytest.mark.parametrize(
    "np_arr, test_items, desired",
    [
        (
            np.array(["hello", "foo", "baz", "!"]),
            ["foo", "bar", "baz"],
            [False, True, True, False],
        ),
        (np.array(["🚀", "🔴", "hi🟡"]), ["🔴", "🟡", "🟢"], [False, True, False]),
        # Optimizations for 0 and 1 test_items
        (np.array(["hello", "world"]), ["hello"], [True, False]),
        (np.array(["hello", "world"]), [], [False, False]),
        # Note: this is a breaking change in the "typed array"
        # refactor, but follows NumPy semantics
        (np.asarray([np.nan, 1]), [np.nan], [False, False]),
        (np.asarray([np.nan, 1]), [np.nan, 1], [False, True]),
        (
            np.ma.MaskedArray([0, 1, 1], mask=[False, True, False]),
            [0, 1],
            [True, False, True],
        ),
        (
            np.ma.MaskedArray([np.nan, 1, 1], mask=[False, True, False]),
            [np.nan, 1],
            [False, False, True],
        ),
        # numpy scalar items are accepted like their Python counterparts
        (np.asarray([1, 2, 3]), [np.int64(2), np.int64(3)], [False, True, True]),
        # numpy floating nan is filtered like a Python float nan, even for
        # np.float32 which (unlike np.float64) is not a `float` subclass
        (
            np.asarray([np.nan, 1.0], np.float32),
            [np.float32(np.nan), np.float32(1.0)],
            [False, True],
        ),
        # nan items never match, irrespective of the array's data type
        (np.array(["a", "nan"]), [np.nan], [False, False]),
        (np.array(["a", "nan"]), ["a", np.nan], [True, False]),
        # integer items outside the array's data type range never match
        (np.array([1, 44], np.int8), [300], [False, False]),
        (np.array([1, 44], np.int8), [300, 1], [True, False]),
        (np.array([1, 44], np.int8), [np.int64(300)], [False, False]),
        (np.array([1, 2], np.uint8), [-1], [False, False]),
        (np.array([1, 2]), [2**64], [False, False]),
        (np.array([1, 2]), [2**64, 1], [True, False]),
    ],
)
def test_isin(np_arr, test_items, desired):
    arr = ndx.asarray(np_arr)
    actual = nda.isin(arr, test_items)

    np.testing.assert_equal(actual.unwrap_numpy(), desired)


@pytest.mark.parametrize(
    "np_arr, test_items",
    [
        # numeric array, string items
        (np.array([1, 2]), ["1"]),
        (np.array([1, 2]), ["1", "x"]),
        (np.array([True, False]), ["True"]),
        # string array, numeric items
        (np.array(["a", "1"]), [1]),
        (np.array(["a", "1"]), [1, 2]),
        # mixed items
        (np.array([1, 2]), [1, "a"]),
        (np.array(["1", "b"]), ["a", 1]),
        # unsupported item types
        (np.array([1, 2]), [np.datetime64("2020-01-01")]),
        (np.array([1, 2]), [b"1", b"2"]),
        # masked arrays
        (np.ma.MaskedArray([1, 2], mask=[False, False]), ["1"]),
        (np.ma.MaskedArray(["a", "1"], mask=[False, False]), [1]),
    ],
)
def test_isin_raises_on_incompatible_items(np_arr, test_items):
    arr = ndx.asarray(np_arr)
    with pytest.raises(TypeError, match="for 'isin' is incompatible with"):
        nda.isin(arr, test_items)


@pytest.mark.parametrize(
    "dtype",
    [
        ndx.int64,
        ndx.utf8,
        ndx.bool,
    ],
)
@pytest.mark.parametrize(
    "mask",
    [
        [True, False, True],
        True,
        False,
        [True],
    ],
)
def test_make_nullable(dtype, mask):
    a = ndx.asarray([1, 2, 3], dtype=dtype)
    m = ndx.asarray(mask)

    result = nda.make_nullable(a, m)
    expected = np.ma.masked_array([1, 2, 3], mask, dtype.unwrap_numpy())
    assert_array_equal(result.unwrap_numpy(), expected)


def test_is_integer_dtype_excludes_boolean():
    assert not nda.is_integer_dtype(ndx.bool)
