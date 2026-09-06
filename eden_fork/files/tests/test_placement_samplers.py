"""Shape / edge-case tests for the support-surface placement samplers.

Pins the regression (#695) where ``torch.multinomial`` raised on an env whose
support points are all invalid (all in holes / unsupported under gravity):
the samplers must fall back to a uniform draw for those rows and flag the
failure via the returned ``valid_mask`` instead of crashing.
"""

import genesis as gs
import pytest
import shapely.geometry
import torch

if not hasattr(gs, "tc_float"):
    gs.tc_float = torch.float32

from eden.managers.terms.events.placement import (
    Gaussian2D,
    _aabb_overlap_mask,
    gaussian_sampler,
    uniform_sampler,
)
from eden.utils.mesh import ExtendedSupportData


def _make_support(num_envs, num_points, valid_mask):
    """Flat +z support plane at the origin with ``num_points`` sample points."""
    pts = torch.zeros(num_points, 2)
    pts[:, 0] = torch.linspace(-0.1, 0.1, num_points)
    transform = torch.eye(4).unsqueeze(0).expand(num_envs, 4, 4).contiguous()
    normal = torch.zeros(num_envs, 3)
    normal[:, 2] = 1.0
    return ExtendedSupportData(
        polygon=shapely.geometry.Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
        transform=transform,
        normal=normal,
        valid_mask=valid_mask,
        sample_points=pts,
        num_sample_points=num_points,
    )


def _asset_aabb(num_envs):
    return torch.zeros(num_envs, 2, 3)  # zero-extent asset → zero offset


def test_aabb_overlap_mask_honors_clearance_and_separates_environments():
    aabb = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
            [[2.0, 2.0, 0.0], [3.0, 3.0, 1.0]],
        ]
    )
    other = torch.tensor(
        [
            [[0.5, 0.5, 0.0], [1.5, 1.5, 1.0]],
            [[3.01, 2.0, 0.0], [4.0, 3.0, 1.0]],
        ]
    )

    assert _aabb_overlap_mask(aabb, other).tolist() == [True, False]
    assert _aabb_overlap_mask(aabb, other, clearance=0.02).tolist() == [True, True]


@pytest.mark.parametrize("num_envs", [1, 2, 4, 7, 64])
def test_uniform_sampler_all_invalid_rows_return_mask_not_raise(num_envs):
    # env 0 valid (support survives the .any() filter); every other env invalid
    # → all-zero weight rows that pre-fix crashed torch.multinomial.
    valid_mask = torch.zeros(num_envs, dtype=torch.bool)
    valid_mask[0] = True
    support = _make_support(num_envs, num_points=4, valid_mask=valid_mask)

    pos, direction, out_mask = uniform_sampler([support], _asset_aabb(num_envs))

    assert pos.shape == (num_envs, 3)
    assert direction.shape == (num_envs, 3)
    assert out_mask.tolist() == valid_mask.tolist()


@pytest.mark.parametrize("num_envs", [1, 2, 4, 7, 64])
def test_gaussian_sampler_all_invalid_rows_return_mask_not_raise(num_envs):
    valid_mask = torch.zeros(num_envs, dtype=torch.bool)
    valid_mask[0] = True
    support = _make_support(num_envs, num_points=4, valid_mask=valid_mask)
    weights = Gaussian2D(mu_x=0.0, mu_y=0.0, var_x=1.0, var_y=1.0).get_probs

    pos, direction, out_mask = gaussian_sampler([support], _asset_aabb(num_envs), gaussian_weights=weights)

    assert pos.shape == (num_envs, 3)
    assert direction.shape == (num_envs, 3)
    assert out_mask.tolist() == valid_mask.tolist()


@pytest.mark.parametrize("num_envs", [1, 2, 4])
def test_gaussian_sampler_valid_row_with_underflowed_weights(num_envs):
    # All envs valid, but a very narrow Gaussian makes every point's weight
    # underflow to exactly 0 → an all-zero probs row on a *valid* env that a
    # ~valid_mask-only guard would miss. Must fall back to uniform, not raise.
    valid_mask = torch.ones(num_envs, dtype=torch.bool)
    support = _make_support(num_envs, num_points=4, valid_mask=valid_mask)
    weights = Gaussian2D(mu_x=0.0, mu_y=0.0, var_x=1e-6, var_y=1e-6).get_probs

    pos, direction, out_mask = gaussian_sampler([support], _asset_aabb(num_envs), gaussian_weights=weights)

    assert pos.shape == (num_envs, 3)
    assert direction.shape == (num_envs, 3)
    assert out_mask.tolist() == valid_mask.tolist()


@pytest.mark.parametrize("num_envs", [1, 2, 4, 7])
def test_gaussian_sampler_underflow_row_samples_only_valid_points(num_envs):
    # A row with BOTH valid points and points inside a hole, whose Gaussian weights all underflow
    # to 0. The zero-sum fallback must draw uniformly over the *valid* points only — never a hole
    # (the all-ones fallback would let multinomial pick an invalidated point while valid_mask stays
    # True). Sample points span x in [-0.1, 0.1]; the hole invalidates the two negative-x points.
    valid_mask = torch.ones(num_envs, dtype=torch.bool)
    support = _make_support(num_envs, num_points=4, valid_mask=valid_mask)  # xs: -0.1, -0.033, 0.033, 0.1
    holes = torch.zeros(num_envs, 1, 2, 3)
    holes[:, 0, 0] = torch.tensor([-0.2, -0.5, -1.0])  # hole min: covers x in [-0.2, 0.0)
    holes[:, 0, 1] = torch.tensor([0.0, 0.5, 1.0])  # hole max
    underflow_weights = lambda pts: torch.zeros(pts.shape[:-1], dtype=torch.float32)  # noqa: E731

    pos, direction, out_mask = gaussian_sampler(
        [support], _asset_aabb(num_envs), holes=holes, gaussian_weights=underflow_weights
    )

    # Every row still has valid (positive-x) points, and the draw only ever lands on them.
    assert out_mask.all()
    assert torch.all(pos[:, 0] >= 0.0)
