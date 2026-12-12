"""float32 products and batched matmul."""

import numpy as np
import pytest

from nrumpy import DimensionMismatchError, InvalidInputError, matmul, matmul_into

_A2 = [[1.0, 2.0], [3.0, 4.0]]
_B2 = [[5.0, 6.0], [7.0, 8.0]]
_C2 = [[19.0, 22.0], [43.0, 50.0]]


@pytest.mark.needs_core
@pytest.mark.parametrize("leaf_size", [0, 1, 64])
def test_float32_hand_product_matches_numpy(leaf_size):
    a = np.array(_A2, dtype=np.float32)
    b = np.array(_B2, dtype=np.float32)
    got = matmul(a, b, leaf_size=leaf_size)
    assert isinstance(got, np.ndarray)
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, np.array(_C2, dtype=np.float32))
    np.testing.assert_array_equal(got, a @ b)


@pytest.mark.needs_core
def test_float32_random_shapes_match_numpy():
    rng = np.random.default_rng(32)
    a = rng.standard_normal((5, 7)).astype(np.float32)
    b = rng.standard_normal((7, 3)).astype(np.float32)
    for leaf in (0, 1, 64):
        got = matmul(a, b, leaf_size=leaf)
        assert got.dtype == np.float32
        np.testing.assert_allclose(got, a @ b, rtol=1e-5, atol=1e-5)


@pytest.mark.needs_core
def test_dtype_follows_the_left_numpy_array_unless_overridden():
    wide = np.array(_A2, dtype=np.float64)
    narrow = np.array(_B2, dtype=np.float32)
    assert matmul(narrow, wide).dtype == np.float32
    assert matmul(wide, narrow).dtype == np.float64
    overridden = matmul(wide, np.array(_B2), dtype=np.float32)
    assert overridden.dtype == np.float32
    np.testing.assert_array_equal(overridden, np.array(_C2, dtype=np.float32))

    listed = matmul(_A2, _B2, dtype="float32")
    assert type(listed) is list
    assert listed == _C2

    half = np.array(_A2, dtype=np.float16)
    cast = matmul(half, np.array(_B2, dtype=np.float16))
    assert cast.dtype == np.float64
    np.testing.assert_array_equal(cast, _C2)


@pytest.mark.parametrize(
    "dtype",
    ["float16", "f32", "int32", np.float16, np.int32, 32],
)
def test_invalid_dtype_raises_invalid_input(dtype):
    with pytest.raises(InvalidInputError, match="dtype"):
        matmul(_A2, _B2, dtype=dtype)


@pytest.mark.needs_core
def test_float32_out_and_into():
    out = np.zeros((2, 2), dtype=np.float32)
    assert matmul(np.array(_A2, dtype=np.float32), _B2, out=out) is out
    np.testing.assert_array_equal(out, np.array(_C2, dtype=np.float32))

    via_into = np.zeros((2, 2), dtype=np.float32)
    assert matmul_into(_A2, _B2, via_into, dtype="float32") is via_into
    np.testing.assert_array_equal(via_into, np.array(_C2, dtype=np.float32))


def test_float32_out_is_rejected_for_a_float64_product():
    with pytest.raises(ValueError, match="dtype"):
        matmul(_A2, _B2, out=np.zeros((2, 2), dtype=np.float32))


@pytest.mark.needs_core
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_batched_product_matches_numpy(dtype):
    rng = np.random.default_rng(11)
    a = rng.standard_normal((4, 5, 7)).astype(dtype)
    b = rng.standard_normal((4, 7, 3)).astype(dtype)
    got = matmul(a, b)
    assert got.shape == (4, 5, 3)
    assert got.dtype == dtype
    np.testing.assert_allclose(got, a @ b, rtol=1e-4, atol=1e-5)
    listed = matmul(a.tolist(), b.tolist(), dtype=dtype)
    assert type(listed) is list
    np.testing.assert_allclose(np.asarray(listed, dtype=dtype), got)


@pytest.mark.needs_core
def test_batch_leaves_agree_on_a_non_power_of_two():
    rng = np.random.default_rng(19)
    a = rng.standard_normal((3, 5, 7))
    b = rng.standard_normal((3, 7, 4))
    results = [matmul(a, b, leaf_size=leaf) for leaf in (0, 1, 64)]
    for result in results:
        np.testing.assert_allclose(result, results[0], rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(results[0], a @ b, rtol=1e-8, atol=1e-8)


@pytest.mark.needs_core
def test_batch_dimension_broadcasts():
    rng = np.random.default_rng(23)
    shared = rng.standard_normal((4, 5))
    batch = rng.standard_normal((3, 5, 2))
    np.testing.assert_allclose(matmul(shared, batch), shared @ batch)
    left = rng.standard_normal((3, 4, 5))
    right = rng.standard_normal((5, 2))
    np.testing.assert_allclose(matmul(left, right), left @ right)
    unit = rng.standard_normal((1, 4, 5))
    np.testing.assert_allclose(matmul(unit, batch), unit @ batch)

    listed = matmul(_A2, [_B2, _B2])
    assert listed == [_C2, _C2]
    assert matmul([_A2, np.eye(2).tolist()], [_B2])[1] == _B2


@pytest.mark.needs_core
def test_empty_numpy_batch_keeps_its_shape():
    left = np.zeros((0, 4, 5), dtype=np.float32)
    right = np.zeros((0, 5, 2), dtype=np.float32)
    got = matmul(left, right)
    assert got.shape == (0, 4, 2)
    assert got.dtype == np.float32
    assert matmul(left, np.zeros((1, 5, 2), dtype=np.float32)).shape == (0, 4, 2)
    assert matmul(np.ones((1, 4, 5)), np.zeros((0, 5, 2))).shape == (0, 4, 2)
    mismatch = np.zeros((2, 5, 2))
    with pytest.raises(DimensionMismatchError, match="not aligned"):
        matmul(np.zeros((0, 4, 5)), mismatch)


@pytest.mark.needs_core
def test_batch_out_is_written_and_returned():
    rng = np.random.default_rng(29)
    a = rng.standard_normal((2, 3, 4))
    b = rng.standard_normal((2, 4, 5))
    out = np.zeros((2, 3, 5))
    assert matmul(a, b, out=out) is out
    np.testing.assert_allclose(out, a @ b)

    narrow = np.zeros((2, 2, 2), dtype=np.float32)
    left = np.stack([np.array(_A2), np.eye(2)]).astype(np.float32)
    right = np.stack([np.array(_B2), np.array(_B2)]).astype(np.float32)
    assert matmul(left, right, out=narrow) is narrow
    np.testing.assert_allclose(narrow, left @ right)


def test_batch_shape_mismatches_and_invalid_inputs():
    with pytest.raises(DimensionMismatchError, match="not aligned"):
        matmul(np.ones((2, 3, 4)), np.ones((3, 4, 5)))
    with pytest.raises(DimensionMismatchError, match="not aligned"):
        matmul(np.ones((2, 3, 4)), np.ones((2, 5, 6)))
    with pytest.raises(DimensionMismatchError, match="not aligned"):
        matmul(np.ones((2, 3)), np.ones((4, 5, 6)))
    with pytest.raises(InvalidInputError, match="batch of matrices"):
        matmul(np.ones((2, 2, 2, 2)), np.ones((2, 2)))
    with pytest.raises(InvalidInputError, match="share a shape"):
        matmul([_A2, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]], [_B2, _B2])
    with pytest.raises(InvalidInputError, match="[Bb]ool"):
        matmul(np.ones((2, 2, 2), dtype=bool), np.eye(2))
    with pytest.raises(ValueError, match="shape"):
        matmul(np.ones((2, 2, 2)), np.ones((2, 2, 2)), out=np.zeros((2, 2)))
    fortran = np.zeros((2, 2, 2), order="F")
    with pytest.raises(ValueError, match="C-contiguous"):
        matmul(np.ones((2, 2, 2)), np.ones((2, 2, 2)), out=fortran)
    with pytest.raises(ValueError, match="dtype"):
        matmul(
            np.ones((2, 2, 2), dtype=np.float32),
            np.ones((2, 2, 2), dtype=np.float32),
            out=np.zeros((2, 2, 2), dtype=np.float64),
        )
