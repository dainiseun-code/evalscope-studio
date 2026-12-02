import numpy as np
import pytest

from evalscope import EvalConfig
from evalscope.metrics.slice_inference import verify_family


@pytest.mark.parametrize(
    ("complement", "boundary_included"),
    [
        (0.4140625, True),
        (np.nextafter(0.4140625, 0.0), False),
        (np.nextafter(0.4140625, 1.0), True),
    ],
)
def test_studentized_inclusive_tail_at_an_exact_or_one_ulp_boundary(
    complement: float, boundary_included: bool
) -> None:
    g = np.repeat(np.arange(80), 2)
    member = np.tile([True, False], 80)
    loss = np.where(member, np.where(g < 39, 0.75, 0.125), complement)
    cfg = EvalConfig(seed=42, inference_rounds=1999)
    (ev,) = verify_family(loss, [member], groups=g, binary=False, config=cfg)
    j = (np.random.default_rng(cfg.seed).integers(80, size=(1999, 80)) < 39).sum(axis=1)
    tail = j >= 41 if boundary_included else j > 41
    assert ev.valid_draws == 1999
    assert ev.p_value == (1 + np.count_nonzero(tail)) / 2000
