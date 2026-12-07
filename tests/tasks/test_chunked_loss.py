import pytest
import torch
import torch.nn.functional as F

from trainlm.tasks import chunked_linear_causal_cross_entropy


def _reference(hidden, weight, labels, bias, mask, z_loss):
    logits = F.linear(hidden[..., :-1, :].float(), weight.float(), bias.float())
    targets = torch.where(mask[..., 1:], labels[..., 1:], -100)
    denominator = targets.ne(-100).sum()
    ce = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
        ignore_index=-100, reduction="sum",
    ) / denominator
    log_z = torch.logsumexp(logits, dim=-1)
    z_value = torch.where(targets.ne(-100), log_z.square(), 0.0).sum() / denominator
    return ce + z_loss * z_value, z_value


def test_chunked_loss_and_gradients_match_full_logits_reference():
    torch.manual_seed(7)
    hidden = torch.randn(2, 5, 4, requires_grad=True)
    weight = torch.randn(9, 4, requires_grad=True)
    bias = torch.randn(9, requires_grad=True)
    labels = torch.randint(0, 9, (2, 5))
    mask = torch.tensor([[1, 1, 0, 1, 1], [1, 1, 1, 0, 1]], dtype=torch.bool)
    expected, expected_z = _reference(hidden, weight, labels, bias, mask, 0.05)
    expected.backward()
    expected_gradients = tuple(value.grad.clone() for value in (hidden, weight, bias))

    for value in (hidden, weight, bias):
        value.grad = None
    actual, actual_z = chunked_linear_causal_cross_entropy(
        hidden, weight, labels, bias=bias, loss_mask=mask, chunk_size=3, z_loss=0.05
    )
    actual.backward()

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_z, expected_z)
    for value, expected_gradient in zip((hidden, weight, bias), expected_gradients):
        torch.testing.assert_close(value.grad, expected_gradient)


def test_chunking_never_projects_more_than_requested(monkeypatch):
    sizes = []
    original = F.linear

    def recording_linear(input, weight, bias=None):
        sizes.append(input.shape[0])
        return original(input, weight, bias)

    monkeypatch.setattr(F, "linear", recording_linear)
    chunked_linear_causal_cross_entropy(
        torch.randn(2, 6, 4), torch.randn(7, 4), torch.randint(0, 7, (2, 6)),
        chunk_size=3,
    )
    assert sizes == [3, 3, 3, 1]


def test_unmasked_ignore_index_uses_only_supervised_targets_in_mean():
    hidden = torch.tensor([[[0.2, -0.1], [0.4, 0.3], [-0.2, 0.5], [0.1, 0.6]]])
    weight = torch.tensor([[0.2, 0.3], [-0.4, 0.5], [0.1, -0.2]])
    labels = torch.tensor([[0, -100, 1, 2]])
    logits = F.linear(hidden[..., :-1, :].float(), weight.float())
    expected = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), labels[..., 1:].reshape(-1),
        ignore_index=-100,
    )

    actual, _ = chunked_linear_causal_cross_entropy(
        hidden, weight, labels, chunk_size=2,
    )

    torch.testing.assert_close(actual, expected)


def test_per_chunk_rematerialization_matches_loss_and_gradients():
    torch.manual_seed(11)
    source = (
        torch.randn(2, 5, 4),
        torch.randn(7, 4),
        torch.randn(7),
    )
    labels = torch.randint(0, 7, (2, 5))

    def run(policy):
        hidden, weight, bias = (
            value.detach().clone().requires_grad_(True) for value in source
        )
        loss, z_value = chunked_linear_causal_cross_entropy(
            hidden,
            weight,
            labels,
            bias=bias,
            chunk_size=3,
            z_loss=0.02,
            rematerialization=policy,
        )
        loss.backward()
        return loss.detach(), z_value.detach(), tuple(
            value.grad for value in (hidden, weight, bias)
        )

    expected = run("disabled")
    actual = run("per_chunk")
    for actual_value, expected_value in zip(actual, expected):
        if isinstance(actual_value, tuple):
            for actual_gradient, expected_gradient in zip(actual_value, expected_value):
                torch.testing.assert_close(actual_gradient, expected_gradient)
        else:
            torch.testing.assert_close(actual_value, expected_value)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"chunk_size": 0}, "chunk_size"),
        ({"z_loss": -1.0}, "z_loss"),
        ({"rematerialization": "layer"}, "rematerialization"),
        ({"loss_mask": torch.zeros(2, 5, dtype=torch.bool)}, "no supervised"),
    ],
)
def test_chunked_loss_rejects_invalid_or_empty_requests(kwargs, message):
    with pytest.raises(ValueError, match=message):
        chunked_linear_causal_cross_entropy(
            torch.randn(2, 5, 4),
            torch.randn(7, 4),
            torch.randint(0, 7, (2, 5)),
            **kwargs,
        )


def test_chunked_loss_keeps_bf16_projection_on_tpu_device_type(monkeypatch):
    from types import SimpleNamespace
    from trainlm.tasks.chunked_loss import _chunk_terms

    seen_dtypes = []
    original = F.linear

    def recording_linear(input, weight, bias=None):
        seen_dtypes.append((input.dtype, weight.dtype, None if bias is None else bias.dtype))
        return original(getattr(input, "_t", input), weight, bias)

    monkeypatch.setattr(F, "linear", recording_linear)

    class _FakeTPUHidden:
        def __init__(self, tensor):
            self._t = tensor
            self.device = SimpleNamespace(type="tpu")
            self.dtype = tensor.dtype

        def to(self, *, dtype):
            return self._t.to(dtype=dtype)

    hidden_bf16 = torch.randn(3, 4, dtype=torch.bfloat16)
    weight_fp32 = torch.randn(7, 4, dtype=torch.float32)
    bias_fp32 = torch.randn(7, dtype=torch.float32)
    labels = torch.randint(0, 7, (3,))

    loss_sum, _ = _chunk_terms(
        _FakeTPUHidden(hidden_bf16),
        weight_fp32,
        labels,
        bias_fp32,
        ignore_index=-100,
        include_z_loss=False,
    )

    assert seen_dtypes == [(torch.bfloat16, torch.bfloat16, torch.bfloat16)]
    assert torch.isfinite(loss_sum)


@pytest.mark.parametrize("chunk_size", [2, 3, 2048])
@pytest.mark.parametrize("z_loss_weight", [0.0, 1e-4])
def test_chunked_logit_soft_cap_matches_full_logits_and_bounds_projection(
    monkeypatch, chunk_size: int, z_loss_weight: float
):
    from types import SimpleNamespace
    from trainlm.tasks import CausalLMTask, LinearCausalLMTrainingView

    torch.manual_seed(17)
    hidden = (torch.randn(2, 6, 4) * 3.0).requires_grad_(True)
    weight = (torch.randn(11, 4) * 2.0).requires_grad_(True)
    bias = torch.randn(11, requires_grad=True)
    labels = torch.randint(0, 11, (2, 6))
    mask = torch.tensor([[1, 1, 1, 0, 1, 1], [1, 1, 0, 1, 1, 1]], dtype=torch.bool)
    soft_cap = 30.0

    logits_full = F.linear(hidden[..., :-1, :].float(), weight.float(), bias.float())
    capped = soft_cap * torch.tanh(logits_full / soft_cap)
    targets = torch.where(mask[..., 1:], labels[..., 1:], -100)
    denom = targets.ne(-100).sum()
    ce = F.cross_entropy(
        capped.reshape(-1, capped.shape[-1]), targets.reshape(-1),
        ignore_index=-100, reduction="sum",
    ) / denom
    if z_loss_weight > 0.0:
        log_z = torch.logsumexp(capped, dim=-1)
        expected_z = torch.where(targets.ne(-100), log_z.square(), 0.0).sum() / denom
        expected_loss = ce + z_loss_weight * expected_z
    else:
        expected_z = None
        expected_loss = ce

    expected_loss.backward()
    expected_grads = tuple(t.grad.clone() for t in (hidden, weight, bias))
    for t in (hidden, weight, bias):
        t.grad = None

    observed_rows: list[int] = []
    orig_linear = F.linear

    def spy_linear(inp, w, b=None):
        observed_rows.append(inp.shape[0])
        return orig_linear(inp, w, b)

    monkeypatch.setattr(F, "linear", spy_linear)

    actual_loss, actual_z = chunked_linear_causal_cross_entropy(
        hidden,
        weight,
        labels,
        bias=bias,
        loss_mask=mask,
        chunk_size=chunk_size,
        z_loss_weight=z_loss_weight,
        logit_soft_cap=soft_cap,
    )
    actual_loss.backward()
    monkeypatch.undo()

    assert all(rows <= chunk_size for rows in observed_rows)
    torch.testing.assert_close(actual_loss, expected_loss, atol=1e-4, rtol=1e-4)
    if expected_z is not None:
        torch.testing.assert_close(actual_z, expected_z, atol=1e-4, rtol=1e-4)
    else:
        assert actual_z is None
    for tensor, exp_grad in zip((hidden, weight, bias), expected_grads):
        torch.testing.assert_close(tensor.grad, exp_grad, atol=1e-4, rtol=1e-4)

    # Verify CausalLMTask full-logits vs chunked_linear parity.
    class _DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = torch.nn.Embedding(11, 4)
            self.proj = torch.nn.Linear(4, 11)
            with torch.no_grad():
                self.proj.weight.copy_(weight.detach())
                self.proj.bias.copy_(bias.detach())

        def get_input_embeddings(self):
            return self.embedding

        def get_output_embeddings(self):
            return self.proj

        def forward(self, input_ids, **kwargs):
            del kwargs
            return SimpleNamespace(logits=self.proj(hidden.detach()))

    model = _DummyModel()
    from trainlm.optimization import inspect_dense_causal_lm
    from trainlm.runtime import TorchRuntime

    rt = TorchRuntime(device="cpu", precision="fp32")
    batch = {"input_ids": labels, "labels": labels, "loss_mask": mask}
    task_full = CausalLMTask(
        loss_implementation="causal_lm",
        z_loss_weight=z_loss_weight or 1e-4,
        logit_soft_cap=soft_cap,
    )
    view = LinearCausalLMTrainingView(
        model=model,
        capabilities=inspect_dense_causal_lm(model),
        hidden_state_provider=lambda _m, _inp: hidden.detach(),
        provider_id="test_soft_cap",
    )
    task_chunked = CausalLMTask(
        loss_implementation="chunked_linear",
        training_view=view,
        logits_chunk_size=2,
        z_loss_weight=z_loss_weight or 1e-4,
        logit_soft_cap=soft_cap,
    )
    res_full = task_full.training_step(model, batch, rt)
    res_chunked = task_chunked.training_step(model, batch, rt)
    torch.testing.assert_close(res_chunked.loss, res_full.loss, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(res_chunked.metrics["z_loss"], res_full.metrics["z_loss"], atol=1e-4, rtol=1e-4)
    assert res_chunked.loss.requires_grad and res_full.loss.requires_grad
