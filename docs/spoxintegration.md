# Interoperating with Spox

[Spox](https://github.com/quantco/spox) defines a Pythonic, direct
interface to the ONNX standard and is an effective way to construct ONNX
graphs. ndonnx builds on Spox and so it is able to provide excellent
interoperability with the lower level interface Spox has when needed.

## When is it useful to interoperate with Spox?

Spox exposes ONNX operators as Python functions following precisely the API of the ONNX specification.
However, the ONNX specification and thus the functions exported by Spox do not follow the [array-API](https://data-apis.org/array-api/), making reuse of existing code difficult.
It is therefore advisable to write the bulk of converter code in ndonnx or higher level frameworks, and only to drop down to Spox when precise interaction with the built graph is required.
This includes:

1.  You want to directly access an ONNX operator that describes your
    intent. High level operators like
    [LSTM](https://github.com/onnx/onnx/blob/main/docs/Operators.md#LSTM)
    or
    [TreeEnsemble](https://github.com/onnx/onnx/blob/main/docs/Operators-ml.md#ai.onnx.ml.TreeEnsemble)
    are not directly accessible from ndonnx since they aren't natural
    array operations.
2.  You want to reuse an existing ONNX model. Spox's
    [Inline](https://spox.readthedocs.io/en/latest/guides/inline.html)
    tool is a powerful utility for this.
3.  You want to dispatch to certain specialized [custom
    operators](https://onnxruntime.ai/docs/reference/operators/add-custom-op.html)
    that go beyond the scope of the ONNX standard. This is also achieved
    via Spox's Inline tool.

## Moving between Spox and ndonnx

### ndonnx to Spox

Extract a [spox.Var][] from an [ndonnx.Array][] using the
[ndonnx.Array.unwrap_spox][] method. This allows you to use Spox to
manipulate the ONNX graph more directly.

```python
import spox
import ndonnx as ndx
import spox.opset.ai.onnx.v20 as op

x = ndx.argument(shape=(2, 1), dtype=ndx.utf8)

var = x.unwrap_spox()

# Freely use Spox
var = op.string_split(var, delimiter=",")
```

While this is trivial in the case of data types with a direct
correspondence in ONNX, arrays with nullable data types like
[ndonnx.nutf8][] must first be decomposed into their constituent parts.
This is achieved via the [ndonnx.Array.disassemble][] method.

```python
import ndonnx as ndx

x = ndx.argument(shape=(2, 1), dtype=ndx.nutf8)

data_var = x.disassemble()["values"]
null_var = x.disassemble()["null"]
```

### Spox to ndonnx

Taking the `var` from the earlier example, we can convert it back to an
[ndonnx.Array][] using the [ndonnx.asarray][] function.

```python
import ndonnx as ndx

x = ndx.argument(shape=(2, 1), dtype=ndx.utf8)

var = x.unwrap_spox()
array = ndx.asarray(var)
```

## Exposing ONNX operators as ndonnx functions

Spox allows you to directly access the standard ONNX operators. The
cleanest way to gain access to operators that ndonnx does not expose is
to wrap the corresponding ONNX operator in a thin function that accepts
and returns ndonnx arrays.
For example, ndonnx does not expose a `one_hot_encode` function, but the
ONNX standard has a [specialized
operator](https://github.com/onnx/onnx/blob/main/docs/Operators-ml.md#ai.onnx.ml.OneHotEncoder)
for exactly this. Bridging through Spox is all it takes to wrap it as a
plain Python function:

```python
from typing import Iterable
import ndonnx as ndx
import spox.opset.ai.onnx.ml.v3 as ml
import onnxruntime as ort
import onnx

def one_hot_encode(x: ndx.Array, categories: Iterable[str]) -> ndx.Array:
    return ndx.asarray(ml.one_hot_encoder(x.unwrap_spox(), cats_strings=categories))

x = ndx.argument(shape=("N",), dtype=ndx.utf8)
y = one_hot_encode(x, ["a", "b", "c"])

model = ndx.build({"x": x}, {"y": y})
onnx.save(model, "one_hot_encode.onnx")

sess = ort.InferenceSession("one_hot_encode.onnx")
out, = sess.run(None, {"x": ["c", "b", "b", "a"]})
print(out)
#> [[0. 0. 1.]
#> [0. 1. 0.]
#> [0. 1. 0.]
#> [1. 0. 0.]]
```

!!! note

    See [value propagation with custom operators](experimental.md#value-propagation-with-custom-operators) on how to ensure that value propagation is functioning even when using custom ONNX operators.
