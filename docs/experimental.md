# Experimental

This section documents features found in the `ndonnx._future`
module. Breaking changes may occur in this module with no prior notice.

## Value propagation with custom operators

ndonnx strives to provide a user experience where operations between
constant arrays produce constant arrays whose values the user may
inspect using the [Array.unwrap_numpy][ndonnx.Array.unwrap_numpy] member function.
However, values cannot be propagated across custom operators by default.
Value propagation may be enabled in scenarios where a custom operator
exists for the onnxruntime in the form of a shared library.
In the following example, `_my_op` builds a single-node ONNX model containing the custom operator and inlines it into the current graph using [spox.inline][].
The decorated function `my_op` enables value propagation for any computation it contains:

```python
import ndonnx as ndx
import onnx
import spox
from ndonnx._future import propagate_with_custom_operators


def _my_op(x: spox.Var) -> spox.Var:
    """Apply the custom operator 'MyOp' of the 'com.example' domain to `x`."""
    tensor = x.unwrap_tensor()
    dtype = onnx.helper.np_dtype_to_tensor_dtype(tensor.dtype)
    node = onnx.helper.make_node("MyOp", ["x"], ["y"], domain="com.example")
    graph = onnx.helper.make_graph(
        [node],
        "my_op",
        [onnx.helper.make_tensor_value_info("x", dtype, tensor.shape)],
        [onnx.helper.make_tensor_value_info("y", dtype, tensor.shape)],
    )
    model = onnx.helper.make_model(
        graph, opset_imports=[onnx.helper.make_opsetid("com.example", 1)]
    )
    return spox.inline(model)(x=x)["y"]


@propagate_with_custom_operators("path/to/shared_library.so")
def my_op(x: ndx.Array) -> ndx.Array:
    return ndx.asarray(_my_op(x.unwrap_spox()))


x = ndx.argument(shape=("N",), dtype=ndx.float64)
model_proto = ndx.build({"x": x}, {"y": my_op(x)})
```

!!! warning

    Using custom operators may limit the portability of your exported ONNX
    model since not all runtimes may implement a non-standard operator.
