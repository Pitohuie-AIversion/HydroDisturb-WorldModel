import pytest

torch = pytest.importorskip("torch")

from flow3d.models.dynamics import CleanQueryModeRes


def test_small_background_change_reaches_rate_and_gradients_under_bf16():
    torch.manual_seed(23)
    model = CleanQueryModeRes(channels=8, width=12, num_heads=3, b_conditioned_delta=True)
    with torch.no_grad():
        model.delta_b_proj.weight.normal_(std=0.001)
        model.delta_b_proj.bias.fill_(0.01)
        model.latent_rate[-1].weight.normal_(std=0.1)
    query = torch.randn(2, 4, 12).bfloat16()
    delta = torch.full((2, 6), 0.0001, requires_grad=True)
    zeros = torch.zeros_like(delta)
    grid = (1, 2, 2)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        # This input is below the quantisation threshold of the archived projection.
        assert torch.equal(model.delta_b_proj(delta), model.delta_b_proj(zeros))
        actual = model.compute_rate(query, grid, delta_b_norm=delta)
        bias_only = model.compute_rate(query, grid, delta_b_norm=zeros)
    merged = query.float() + model.delta_b_proj(delta)[:, None]
    expected = model.latent_rate(merged + model.query_mlp(merged)).transpose(1, 2).reshape_as(actual)
    assert torch.equal(actual, expected)
    assert not torch.equal(actual, bias_only)
    grads = torch.autograd.grad(actual.square().mean(), (delta, model.delta_b_proj.weight))
    for grad in grads:
        assert torch.isfinite(grad).all() and torch.count_nonzero(grad)


@pytest.mark.parametrize("enabled", [True, False])
def test_unconditioned_rate_retains_original_autocast_computation(enabled):
    model = CleanQueryModeRes(channels=8, width=12, num_heads=3, b_conditioned_delta=enabled)
    with torch.no_grad():
        model.latent_rate[-1].weight.normal_()
    query = torch.randn(2, 4, 12).bfloat16()
    delta = None if enabled else torch.zeros(2, 6)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = model.compute_rate(query, (1, 2, 2), delta_b_norm=delta)
        expected = model.latent_rate(query + model.query_mlp(query)).transpose(1, 2).reshape_as(actual).float()
    assert torch.equal(actual, expected)
