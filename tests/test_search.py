import numpy as np

from arc.search import search_program


def test_search_recovers_single_rotate():
    inp = np.array([[1, 2], [3, 4]])
    out = np.rot90(inp, k=1)
    program = search_program([(inp, out)], max_depth=1)
    assert program is not None
    assert np.array_equal(program.apply(inp), out)


def test_search_recovers_palette_swap_within_input_colours():
    inp = np.array([[0, 1, 1], [1, 0, 1]])
    out = np.array([[1, 1, 1], [1, 1, 1]])  # 0 -> 1
    program = search_program([(inp, out)], max_depth=1)
    assert program is not None
    assert np.array_equal(program.apply(inp), out)


def test_search_returns_none_when_no_program_fits():
    inp = np.array([[1, 2]])
    out = np.array([[9, 9, 9, 9]])  # incompatible shape, depth 1 cannot match
    program = search_program([(inp, out)], max_depth=1)
    assert program is None


def test_search_handles_multiple_train_pairs():
    pairs = [
        (np.array([[1, 0]]), np.array([[0, 1]])),
        (np.array([[2, 0]]), np.array([[0, 2]])),
    ]
    program = search_program(pairs, max_depth=1)
    assert program is not None
    for inp, out in pairs:
        assert np.array_equal(program.apply(inp), out)
