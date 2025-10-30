import pytest
from hierarchical_model_v02.hierarchical_encoder import LevelSpec


@pytest.mark.parametrize(
    "column,lengths,m_strengths",
    [
        ("industry", [2, 4, 6], None),
        ("sector", [2], [100]),
        ("zip", [5, 9], [10, 5]),
        ("code", [], None),  # empty lengths
        ("x", [1, 2], []),  # empty m_strengths
    ],
)
def test_initialization(column, lengths, m_strengths):
    spec = LevelSpec(column=column, lengths=lengths, m_strengths=m_strengths)
    assert spec.column == column
    assert spec.lengths == lengths
    assert spec.m_strengths == m_strengths


@pytest.mark.parametrize(
    "spec,expected_repr",
    [
        (LevelSpec("industry", [2, 4, 6]), "industry"),
        (LevelSpec("zip", [5, 9], [10, 5]), "zip"),
    ],
)
def test_repr_and_str(spec, expected_repr):
    assert expected_repr in repr(spec)
    assert expected_repr in str(spec)


@pytest.mark.parametrize(
    "spec1,spec2,should_equal",
    [
        (LevelSpec("a", [1, 2], [10, 5]), LevelSpec("a", [1, 2], [10, 5]), True),
        (LevelSpec("a", [1, 2], [10, 5]), LevelSpec("b", [1, 2], [10, 5]), False),
        (LevelSpec("a", [1, 2], None), LevelSpec("a", [1, 2], None), True),
        (LevelSpec("a", [1, 2], None), LevelSpec("a", [1, 2], [10, 5]), False),
    ],
)
def test_equality(spec1, spec2, should_equal):
    if should_equal:
        assert spec1 == spec2
    else:
        assert spec1 != spec2


@pytest.mark.parametrize(
    "column,lengths",
    [
        ("bad", "not_a_list"),
        ("bad", 123),
        ("bad", None),
    ],
)
def test_lengths_type_error(column, lengths):
    with pytest.raises(TypeError):
        LevelSpec(column=column, lengths=lengths)


@pytest.mark.parametrize(
    "column",
    [123, None, 1.5, [], {}],
)
def test_column_type_error(column):
    with pytest.raises(TypeError):
        LevelSpec(column=column, lengths=[1, 2])


@pytest.mark.parametrize(
    "m_strengths",
    ["not_a_list", 123, 1.5, {}, ["a", "b"], [None, 1]],
)
def test_m_strengths_type_error(m_strengths):
    with pytest.raises(TypeError):
        LevelSpec(column="x", lengths=[1, 2], m_strengths=m_strengths)


def test_lengths_monotonicity():
    # Non-monotonic lengths
    with pytest.raises(ValueError):
        LevelSpec(column="x", lengths=[2, 1, 3])


def test_lengths_negative_and_zero():
    # Negative and zero lengths
    with pytest.raises(ValueError):
        LevelSpec(column="x", lengths=[0, 2])
    with pytest.raises(ValueError):
        LevelSpec(column="x", lengths=[-1, 2])


def test_m_strengths_length_mismatch():
    # m_strengths length mismatch
    with pytest.raises(ValueError):
        LevelSpec(column="x", lengths=[1, 2, 3], m_strengths=[1, 2])


def test_empty_column_name():
    with pytest.raises(ValueError):
        LevelSpec(column="", lengths=[1, 2])


def test_column_whitespace():
    # Accepts whitespace, but not empty
    spec = LevelSpec(column=" ", lengths=[1, 2])
    assert spec.column == " "


def test_lengths_large_values():
    # Large lengths
    spec = LevelSpec(column="x", lengths=[100, 200, 300])
    assert spec.lengths == [100, 200, 300]


def test_m_strengths_float_and_int():
    # Accepts float and int
    spec = LevelSpec(column="x", lengths=[1, 2], m_strengths=[1.0, 2])
    assert spec.m_strengths == [1.0, 2]
