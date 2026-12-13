# Copyright (c) QuantCo 2023-2026
# SPDX-License-Identifier: BSD-3-Clause

import warnings

import numpy as np
import pytest

import ndonnx as ndx

ARRAYS = [np.linspace(-10, 10, 10), np.array([])]

FLOAT_DTYPES = [np.float32, np.float64]


def _compare_to_numpy(ndx_fun, np_fun, np_array):
    candidate = ndx_fun(ndx.asarray(np_array))
    expectation = np_fun(np_array)
    np.testing.assert_allclose(candidate.unwrap_numpy(), expectation, rtol=1e-5)


@pytest.mark.parametrize(
    "name",
    [
        "sin",
        "cos",
        "tan",
        "cosh",
        "tanh",
        "sinh",
        "arcsin",
        "arccos",
        "arctan",
        "arccosh",
        "arctanh",
        "arcsinh",
    ],
)
@pytest.mark.parametrize("np_arr", ARRAYS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_trigonometric(name, np_arr, dtype):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # function names are using "arc" for compatibility with numpy v1
        array_api_name = name.replace("arc", "a")
        _compare_to_numpy(
            getattr(ndx, array_api_name), getattr(np, name), np_arr.astype(dtype)
        )


@pytest.mark.parametrize("name", ["sin", "cos", "tanh"])
def test_trigonometric_float64_native(name):
    # onnxruntime implements these functions natively for float64, so no lossy cast may occur.
    np_arr = np.linspace(-10, 10, 50)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        candidate = getattr(ndx, name)(ndx.asarray(np_arr)).unwrap_numpy()
    assert candidate.dtype == np.float64
    np.testing.assert_allclose(candidate, getattr(np, name)(np_arr), rtol=1e-12)
