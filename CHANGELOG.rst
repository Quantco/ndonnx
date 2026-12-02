.. Versioning follows semantic versioning, see also
   https://semver.org/spec/v2.0.0.html. The most important bits are:
   * Update the major if you break the public API
   * Update the minor if you add new functionality
   * Update the patch if you fixed a bug

Changelog
=========

0.23.2 (unreleased)
-------------------

**Bug fix**

- :func:`ndonnx.where` now returns correct results for ``uint64`` values larger than ``2**53`` when executed with onnxruntime.

**Other change**

- :func:`ndonnx.any`, :func:`ndonnx.all`, :func:`ndonnx.max`, and :func:`ndonnx.min` now yield more efficient graphs and preserve statically known output shapes.


0.23.1 (2026-11-25)
-------------------

**Bug fixes**

- :func:`ndonnx.result_type` now accepts NumPy scalars (e.g. ``numpy.int64``) and, following NumPy, treats them as their data type. Previously, they raised an ``AttributeError`` or, in the case of ``numpy.float64``, were treated like a Python ``float``.
- The ``ndonnx.types.NestedSequence`` type hint now includes NumPy's numeric and boolean scalar types, so type checkers accept e.g. ``ndonnx.asarray([numpy.int8(1)])``.

**Other change**

- ``ndonnx.cumulative_sum`` with ``include_initial=True`` now yields more efficient graphs.
- Ndonnx produces more efficient graphs for ``where`` operations with boolean operands.


0.23.0 (2026-09-29)
-------------------

**Breaking change**

- Removed functions, methods, and aliases that have been deprecated since 0.10.0. Use the following replacements instead:

  - ``ndonnx.Array.null`` → :func:`ndonnx.extensions.get_mask`
  - ``ndonnx.Array.values`` → :func:`ndonnx.extensions.get_data`
  - ``ndonnx.Array.to_numpy`` → :meth:`ndonnx.Array.unwrap_numpy`
  - ``ndonnx.Array.spox_var`` → :meth:`ndonnx.Array.unwrap_spox` (or :meth:`ndonnx.Array.disassemble`)
  - ``ndonnx.DType.to_numpy_dtype`` → :meth:`ndonnx.DType.unwrap_numpy`
  - ``ndonnx.shape`` → :attr:`ndonnx.Array.dynamic_shape`
  - ``ndonnx.additional`` → :mod:`ndonnx.extensions`
  - ``ndonnx.array`` → :func:`ndonnx.argument`
  - ``ndonnx.from_spox_var`` → :func:`ndonnx.asarray`
  - ``ndonnx.Floating`` → :func:`ndonnx.extensions.is_float_dtype`
  - ``ndonnx.Integral`` → :func:`ndonnx.extensions.is_integer_dtype`
  - ``ndonnx.Numerical`` → :func:`ndonnx.extensions.is_numeric_dtype`
  - ``ndonnx.CoreType`` → :func:`ndonnx.extensions.is_onnx_dtype`
  - ``ndonnx.Nullable`` and ``ndonnx.NullableCore`` → :func:`ndonnx.extensions.is_nullable_dtype`
  - ``ndonnx.NullableFloating`` → :func:`ndonnx.extensions.is_nullable_float_dtype`
  - ``ndonnx.NullableIntegral`` → :func:`ndonnx.extensions.is_nullable_integer_dtype`
  - ``ndonnx.UnsupportedOperationError`` and ``ndonnx.CastError`` → these are no longer raised; catch ``TypeError`` instead.

**New feature**

- ndonnx's public interface now accepts objects of the following NumPy types (or a subset thereof):
  - ``numpy.float16``
  - ``numpy.float32``
  - ``numpy.float64``
  - ``numpy.int8``
  - ``numpy.int16``
  - ``numpy.int32``
  - ``numpy.int64``
  - ``numpy.uint8``
  - ``numpy.uint16``
  - ``numpy.uint32``
  - ``numpy.uint64``
  - ``numpy.bool``
  - ``numpy.datetime64``
  - ``numpy.timedelta64``

**Other change**

- Models built with ndonnx now expect the operator support found in ``onnxruntime >=1.26.0``.


0.22.0 (2026-09-21)
-------------------

**New features**

- Added support for :func:`ndonnx.log1p` and :func:`ndonnx.expm1`.
- Most functions and methods accepting ``dtype`` as an argument now support the following additional aliases: ``datetime64[s]``, ``datetime64[ms]``, ``datetime64[us]``, ``datetime64[ns]``, ``timedelta64[s]``, ``timedelta64[ms]``, ``timedelta64[us]``, ``timedelta64[ns]``.
- Arrays with timedelta or datetime data types now support the ``ndonnx.extensions.isin`` operation.

**Other change**

- Fixed deprecation warnings emitted from ``numpy >=2.5``.


0.21.0 (2026-08-07)
-------------------

**Dependencies**

- ndonnx now requires ``python>=3.11`` and ``numpy>=2``.

**New feature**

- Most functions and methods accepting ``dtype`` as an argument now support the following aliases:
  - ``bool``: ``ndonnx.bool``
  - ``int``: ``ndonnx.int64``
  - ``float``: ``ndonnx.float64``
  - ``"bool"``: ``ndonnx.bool``
  - ``"int"``: ``ndonnx.int64``
  - ``"float"``: ``ndonnx.float64``
  - ``"int8"``: ``ndonnx.int8``
  - ``"int16"``: ``ndonnx.int16``
  - ``"int32"``: ``ndonnx.int32``
  - ``"int64"``: ``ndonnx.int64``
  - ``"uint8"``: ``ndonnx.uint8``
  - ``"uint16"``: ``ndonnx.uint16``
  - ``"uint32"``: ``ndonnx.uint32``
  - ``"uint64"``: ``ndonnx.uint64``
  - ``"float16"``: ``ndonnx.float16``
  - ``"float32"``: ``ndonnx.float32``
  - ``"float64"``: ``ndonnx.float64``


0.20.0 (2026-06-16)
-------------------

**New feature**

- The `:func:ndonnx.build` function gained the optional ``input_prefix`` and ``output_prefix`` arguments and the ``ndonnx_schema`` metadata schema was amended accordingly.


0.19.0 (2026-05-15)
-------------------

**New feature**

- The :mod:`~ndonnx.extensions` module now publicly exposes the :func:`~ndonnx.extensions.is_nullable_numeric_dtype` and :func:`~ndonnx.extensions.get_data` functions.


0.18.2 (2026-05-06)
-------------------

**Bug fix**

- Fixed an issue whereby any unused inputs dropped via the `drop_unused` argument to :func:`ndonnx.build` were still included in `ndonnx_schema`.


0.18.1 (2026-04-22)
-------------------

**Bug fix**

- Fixed a regression that forbade using the modulo operator between integers and floats.


0.18.0 (2026-04-07)
-------------------

**New feature**

- :func:`ndonnx.take` and :func:`ndonnx.take_along_axis` can now be used with datetime and timedelta data types.

**Bug fix**

- :func:`ndonnx.take` and :func:`ndonnx.take_along_axis` now validate their ``indices`` and ``axis`` arguments in adherence with the array-api standard.

0.17.4 (2026-03-23)
-------------------

**Bug fixes**

- Reverse true division now works for nullable numeric arrays, so expressions such as ``1 / arr`` behave correctly.
- :func:`ndonnx.result_type` now raises ``ValueError`` if called without any arguments.
- Invalid array-based slice bounds now raise ``IndexError`` during indexing.
- Datetime ``put`` operations now reject values with a mismatched dtype.
- Boolean mask ``__setitem__`` now raises ``TypeError`` when the value has too many dimensions, matching NumPy.

0.17.3 (2026-03-10)
-------------------

**Bug fix**

- Integer floordiv (``//``) is now computed correctly even for very large integers.

0.17.2 (2026-02-13)
-------------------

**Other change**

- :func:`ndonnx.Array.dynamic_size` now produces more efficient graphs.


0.17.1 (2025-12-05)
-------------------

**Bug fix**

- The masks of nullable arrays are now concatenated correctly.


0.17.0 (2025-12-01)
-------------------

**Breaking change**

- :func:`ndonnx.clip` now behaves like NumPy when an integer dtype array and float type min or max values are given.

**Other change**

- Reduction operations now produce more efficient graphs.


0.16.0 (2025-08-20)
-------------------

**Bug fix**

- :func:`ndonnx.repeat` now works correctly for zero-sized inputs on the minimum supported onnxruntime 1.20.1.

**New feature**

- :func:`ndonnx.max` (:func:`ndonnx.min`) now returns the minimum (maximum) value for the input data type if the reduction takes place over a zero-sized input.
- :func:`ndonnx.arange` now also allows arrays as inputs.


0.15.0 (2025-08-13)
-------------------

**New feature**

- :func:`ndonnx.repeat` is now implemented for all built-in data types.

**Other changes**

- Improve stacklevel presented of various deprecation warnings.


0.14.0 (2025-07-21)
-------------------

**Bug fixes**

- Fix a bug in :meth:`ndonnx.Array.__setitem__` that occurred when all of the following applied:
  - An ``Ellipsis`` was part of the key
  - The ``Ellipsis`` expanded to at least one dimension
  - The ``Ellipsis`` was not the last element of the key
  - The assigned value was not a scalar or 1D array with length 1.
- :meth:`ndonnx.Array.dynamic_shape` now returns a rank-0 array for all input ranks.
- The error message of the ``IndexingError`` raise by :meth:`ndonnx.Array.__setitem__` when providing a tuple-key containing int64-arrays is now accurate.
- Using `slice` objects in the :meth:`ndonnx.Array.__setitem__` no longer require value propagation.
- :meth:`ndonnx.Array.__setitem__` now correctly handles boolean masks for arrays of two or more dimensions.
- Operations between NumPy and ndonnx arrays now correctly call the reverse dunder methods such as :meth:`ndonnx.Array.__radd__` where appropriate.
- Operations between ``numpy.generic`` and :class:`ndonnx.Array` objects now follow the regular type promotion logic.
- The following dunder operations on :class:`ndonnx.Array` now correctly return ``NotImplemented`` if one of the operands is not of type ``numpy.ndarray | ndonnx.Array | bool | str | int | float``: ``__add__``, ``__radd__``, ``__and__``, ``__rand__``, ``__floordiv__``, ``__rfloordiv__``, ``__ge__``, ``__gt__``, ``__le__``, ``__lshift__``, ``__rlshift__``, ``__lt__``, ``__matmul__``, ``__rmatmul__``, ``__mod__``, ``__rmod__``, ``__mul__``, ``__rmul__``, ``__or__``, ``__ror__``, ``__pow__``, ``__rpow__``, ``__rshift__``, ``__rrshift__``, ``__sub__``, ``__rsub__``, ``__truediv__``, ``__rtruediv__``, ``__xor__``, ``__rxor__``, ``__eq__``, ``__ne__``

**New workarounds for missing onnxruntime implementations**

- :func:`ndx.any` and :func:`ndx.all` now correctly propagate values even if the input is zero-sized.
- :func:`ndonnx.arange` now follows NumPy's semantics for extremely large start, stop, and step values.
- :func:`ndonnx.min`, :func:`ndonnx.max`, :func:`ndonnx.minimum`, :func:`ndonnx.maximum`, and :func:`ndonnx.clip` now produce correct results for very large values in int64 arrays.


0.13.0 (2025-05-27)
-------------------

**Bug fixes**

- :func:`ndonnx.concat` no longer raises an error if ``axis=None``, the resulting data type is ``int32`` or ``int64``, and one of the provided arrays is zero-sized.
- :func:`ndonnx.__array_namespace_info__.capabilities()` now reports the number of supported dimensions via the ``"max dimensions"`` entry rather than ``"max rank"``.
- Add missing onnxruntime workaround for ``uint32`` inputs to :func:`ndonnx.min` and :func:`ndonnx.max`.
- Fix array instantiation with :func:`ndonnx.asarray` and very large Python integers for ``uint64`` data types.
- Fix passing an Python scalar as the second argument to :func:`ndonnx.where`.
- Calling :func:`ndonnx.roll` on zero-sized inputs no longer causes a segfault on Linux.


**New features**

- The :class:`ndonnx.TimeDelta64DType` and :class:`ndonnx.DateTime64DType` gained support for milli and microseconds as units.
- :func:`ndonnx.where` now promotes time units between the two branches.
- Addition, multiplication, division, and subtraction between arrays with timedelta or datetime data types now support promotion between time units.
- Comparison operations between arrays with timedelta or datetime data types now support promotion between time units.
- Added :attr:`ndonnx.__array_api_version__` reporting the latest supported version of the Array API specification.


0.12.0 (2025-05-15)
-------------------

**Bug fix**

- The modulo operator (``%``) now correctly follows Python's semantics if the second argument is negative.


**New features**

- Support the 2024.12 version of the Array API (except ``nextafter``).


0.11.0 (2025-05-08)
-------------------

**Bug fix**

- :func:`ndonnx.mean`, :func:`ndonnx.var`, and :func:`ndonnx.std` now produce correct results if axes outside the range of `[-1, 1]` are given.


**Other change**

- Address various deprecation warnings.


0.10.1 (2025-04-01)
-------------------

Technical release to address a PyPI publishing issue.



0.10.0 (2025-04-01)
-------------------

**Breaking change**

- Removed the deprecated :func:`ndonnx.promote_nullable` function. Use :func:`ndonnx.extensions.make_nullable` instead.
- The existing (private) tooling to define custom data types has been removed.
- The :func:`ndonnx.Array.len` member function has been removed since it is neither defined by ``numpy.ndarray`` nor the Array-API.
- :func:`ndonnx.Array.size` now returns `int | None` in accordance to with the Array-API rather than a :class:`~ndonnx.Array` instance.


**Bug fixes**

- The following functions now correctly take the ``keepdims`` argument into account:
  - :meth:`ndonnx.Array.sum`
  - :meth:`ndonnx.Array.prod`
  - :meth:`ndonnx.Array.max`
  - :meth:`ndonnx.Array.min`
  - :meth:`ndonnx.Array.all`
  - :meth:`ndonnx.Array.any`


**New features**

- ndonnx gained partial support for `float16` data types.
- The following functions are now exposed in the ndonnx namespace in accordance to the Array-API standard:
  - :func:`ndonnx.__array_namespace_info__`
  - :func:`ndonnx.maximum`
  - :func:`ndonnx.minimum`
  - :func:`ndonnx.meshgrid`
  - :func:`ndonnx.moveaxis`
  - :func:`ndonnx.tile`
  - :func:`ndonnx.unstack`
  - :func:`ndonnx.vecdot`
- The newly added :mod:`ndonnx.extensions` module exposes the following functions:
  - :func:`~ndonnx.extensions.datetime_to_year_month_day`
  - :func:`~ndonnx.extensions.fill_null`
  - :func:`~ndonnx.extensions.get_mask`
  - :func:`~ndonnx.extensions.is_float_dtype`
  - :func:`~ndonnx.extensions.is_integer_dtype`
  - :func:`~ndonnx.extensions.is_nullable_dtype`
  - :func:`~ndonnx.extensions.is_nullable_float_dtype`
  - :func:`~ndonnx.extensions.is_nullable_integer_dtype`
  - :func:`~ndonnx.extensions.is_numeric_dtype`
  - :func:`~ndonnx.extensions.is_onnx_dtype`
  - :func:`~ndonnx.extensions.is_signed_integer_dtype`
  - :func:`~ndonnx.extensions.s_time_unit`
  - :func:`~ndonnx.extensions.is_unsigned_integer_dtype`
  - :func:`~ndonnx.extensions.isin`
  - :func:`~ndonnx.extensions.make_nullable`
  - :func:`~ndonnx.extensions.put`
  - :func:`~ndonnx.extensions.shape` (deprecated in favor of :func:`ndonnx.Array.dynamic_shape`)
  - :func:`~ndonnx.extensions.static_map`
- Arrays now expose the :meth:`ndonnx.Array.device` property to improve Array API compatibility. Note that serializing an ONNX model inherently postpones device placement decisions to the runtime so currently one abstract device is supported.
- The :class:`~ndonnx.Array` object gained the following member functions:
  - :func:`~ndonnx.Array.disassemble`
  - :func:`~ndonnx.Array.dynamic_shape`
  - :func:`~ndonnx.Array.dynamic_size`
  - :func:`~ndonnx.Array.unwrap_numpy`
  - :func:`~ndonnx.Array.unwrap_spox`


**Deprecations**

- :func:`ndonnx.array` is deprecated in favor of :func:`ndonnx.argument`.
- :mod:`ndonnx.additional` is deprecated in favor of :func:`ndonnx.extensions`.
- :func:`ndonnx.from_spox_var` is deprecated in favor of :func:`ndonnx.asarray`.
- :type:`ndonnx.Nullable` is deprecated in favor of :func:`ndonnx.extensions.is_nullable_dtype`
- :type:`ndonnx.NullableFloating` is deprecated in favor of :func:`ndonnx.extensions.is_nullable_float_dtype`
- :type:`ndonnx.NullableIntegral` is deprecated in favor of :func:`ndonnx.extensions.is_nullable_integer_dtype`
- :type:`ndonnx.Floating` is deprecated in favor of :func:`ndonnx.extensions.is_float_dtype`
- :type:`ndonnx.Integral` is deprecated in favor of :func:`ndonnx.extensions.is_integer_dtype`
- :type:`ndonnx.Numerical` is deprecated in favor of :func:`ndonnx.extensions.is_numeric_dtype`
- :type:`ndonnx.CoreType` is deprecated in favor of :func:`ndonnx.extensions.is_onnx_dtype`
- :type:`ndonnx.NullableCore` is deprecated in favor of :func:`ndonnx.extensions.is_nullable_dtype`
- :class:`ndonnx.UnsupportedOperationError` is deprecated in favor of :class:`TypeError`
- :class:`ndonnx.CastError` is deprecated in favor of :class:`TypeError`


**Other changes**

- :func:`~ndonnx.additional.make_nullable` can no longer be used for custom data types.


0.9.3 (2024-10-25)
------------------

- Reduced the number of unnecessary casts in :func:`ndonnx.argmax` and :func:`ndonnx.argmin`.


0.9.2 (2024-10-03)
------------------

- Technical release with source distribution.


0.9.1 (2024-10-01)
------------------

**Bug fix**

- Fixed a bug in the construction of nullable arrays using :func:`ndonnx.asarray` where the shape of the null field would not match the values field if the provided `np.ma.MaskedArray`'s mask was scalar.
- Fixed a bug in the implementation of :func:`ndonnx.ones_like` where the static shape was being used to construct the array of ones.


0.9.0 (2024-08-30)
------------------

**New features**

- User defined data types can now define how arrays with that dtype are constructed by implementing the ``make_array`` function.
- User defined data types can now define how they are indexed (via ``__getitem__``) by implementing the ``getitem`` function.
- :class:`ndonnx.NullableCore` is now public, encapsulating nullable variants of `CoreType`s exported by ndonnx.

**Bug fixes**

- Various operations that depend on the array's shape have been updated to work correctly with lazy arrays.
- :func:`ndonnx.cumulative_sum` now correctly applies the ``include_initial`` parameter and works around missing onnxruntime kernels for unsigned integral types.
- :func:`ndonnx.additional.make_nullable` applies broadcasting to the provided null array (instead of reshape like it did previously). This allows writing ``make_nullable(x, False)`` to turn an array into nullable.
- User-defined data types that implement :class:`ndonnx._core.UniformShapeOperations` may now implement :func:`ndonnx.where` without requiring both data types be promotable.

**Breaking change**

- Iterating over dynamic dimensions of :class:`~ndonnx.Array` is no longer allowed since it commonly lead to infinite loops when used without an explicit break condition.


0.8.0 (2024-08-22)
------------------

**Bug fixes**

- Fixes parsing numpy arrays of type ``object`` (consisting of strings) as ``utf8``. Previously this worked correctly only for 1d arrays.

**Breaking change**

- :meth:`ndonnx.Array.shape` now strictly returns a ``tuple[int | None, ...]``, with unknown dimensions denoted by ``None``. This relies on ONNX shape inference for lazy arrays.


0.7.0 (2024-08-12)
------------------

**New features**

- Expose the :func:`ndonnx.isdtype` function.
- Custom data types can now override array functions:
   - :func:`ndonnx.zeros`
   - :func:`ndonnx.zeros_like`
   - :func:`ndonnx.ones`
   - :func:`ndonnx.ones_like`
   - :func:`ndonnx.full`
   - :func:`ndonnx.full_like`
   - :func:`ndonnx.arange`
   - :func:`ndonnx.arange`
   - :func:`ndonnx.eye`
   - :func:`ndonnx.tril`
   - :func:`ndonnx.triu`
   - :func:`ndonnx.linspace`
   - :func:`ndonnx.where`
- The :class:`ndonnx._experimental.UniformShapeOperations` now provides implementations of shape operations that are generic across all data types where each constituent field has the same shape (that of the overall array).

**Other changes**

- Fixed various deprecation warnings.
- Invoking a function using arrays with data types that lack a corresponding implementation now raise a :class:`UnsupportedOperationError`.

**Bug fixes**

- Numerical operations like :func:`sin` now raise :class:`UnsupportedOperationError` when invoked using invalid data types like ``ndx.utf8`` rather than implicitly casting.
- Fixes bug causing a promotion error when implementing numerical operations like :func:`add` that involve type promotion.
- Fixes scalar promotion logic to more accurately reflect the Array API standard. Promotion requires at least one array to be present and scalars adopt the dtype of the arrays being promoted with it. `ndx.utf8` and `ndx.nutf8` cannot be promoted with any other dtypes.
- Fixes failure when broadcasting nullable data type arrays together in :func:`broadcast_arrays`.


0.6.1 (2024-07-12)
------------------

**Bug fixes**

- Division now complies more strictly with the Array API standard by returning a floating-point result regardless of input data types.


0.6.0 (2024-07-11)
------------------

**Other changes**

- ``ndonnx.promote_nullable`` is now publicly exported.


0.5.0 (2024-07-01)
------------------

**Other changes**

- ndonnx now exports type annotations.

**Bug fixes**

- ``__array_namespace__`` now accepts the optional ``api_version`` argument to specify the version of the Array API to use.


0.4.0 (2024-05-16)
------------------

**Breaking changes**

- The constant propagated value is no longer accessed from the ``eager_value`` property but instead the ``to_numpy()`` method.
- Non Array API functions have been moved to the ``ndonnx.additional`` namespace.
