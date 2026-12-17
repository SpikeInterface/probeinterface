import numpy as np
import pytest

from probeinterface.utils import generate_unique_ids, import_safely


def test_good_import():
    np = import_safely("numpy")
    assert np.__name__ == "numpy"


def test_handle_import_error():
    with pytest.raises(ImportError):
        import_safely("not_a_real_package")


def test_generate_unique_ids_gives_up(monkeypatch):
    calls = []
    randint = np.random.randint

    def counting_randint(*args):
        calls.append(args)
        if len(calls) > 100:
            raise RuntimeError("generate_unique_ids does not stop retrying")
        return randint(*args)

    monkeypatch.setattr(np.random, "randint", counting_randint)

    # only 10 possible values for 32 ids
    with pytest.raises(ValueError, match="Can not generate 32 unique ids"):
        generate_unique_ids(0, 10, 32, trials=5)
    assert len(calls) == 6
