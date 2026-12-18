import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from churn_clv import config, db  # noqa: E402
from churn_clv.simulate import simulate  # noqa: E402


@pytest.fixture(scope="session")
def small():
    return simulate(seed=11, n=1500)


@pytest.fixture(scope="session")
def small_db(small, tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "test.db"
    db.save(small, path, write_csv=False)
    return path


@pytest.fixture(scope="session")
def feats(small_db):
    return db.features(config.SCORE_CUTOFF, small_db)
