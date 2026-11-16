"""The memory-saving training loss must give the same value and gradients as the model's own."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import train_lora


def tiny_model():
    config = transformers.GPT2Config(n_layer=2, n_head=2, n_embd=32, vocab_size=97, n_positions=64,
                                     resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)  # fmt: skip
    torch.manual_seed(0)
    model = transformers.GPT2LMHeadModel(config)
    lora = peft.LoraConfig(r=4, lora_alpha=4, target_modules=["c_attn"], init_lora_weights=False)
    return peft.get_peft_model(model, lora)


def test_matches_reference_loss_and_gradients():
    model = tiny_model()
    ids = torch.randint(0, 97, (1, 40))
    labels = ids.clone()
    labels[0, :11] = -100
    labels[0, 20:27] = -100

    reference = model(input_ids=ids, labels=labels).loss
    reference.backward()
    expected = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad()

    sparse = train_lora.SparseLoss(model, chunk=5).train()
    loss = sparse(input_ids=ids, labels=labels)["loss"]
    loss.backward()
    assert torch.allclose(loss, reference, atol=1e-5)
    assert expected
    for name, param in model.named_parameters():
        if name in expected:
            assert torch.allclose(param.grad, expected[name], atol=1e-5), name

    with torch.no_grad():
        assert torch.allclose(sparse.eval()(input_ids=ids, labels=labels)["loss"], reference, atol=1e-5)


def test_sequence_weights_scale_loss_and_gradients():
    """A weight of -0.5 must give -0.5 times the loss and gradients (policy-gradient use)."""
    model = tiny_model()
    ids = torch.randint(0, 97, (2, 30))
    labels = ids.clone()
    labels[:, :8] = -100
    sparse = train_lora.SparseLoss(model, chunk=7).train()

    grads = []
    for row, weight in ((0, 1.0), (1, 1.0)):
        model.zero_grad()
        sparse(input_ids=ids[row : row + 1], labels=labels[row : row + 1])["loss"].backward()
        grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
    model.zero_grad()
    weights = torch.tensor([2.0, -0.5])
    sparse(input_ids=ids, labels=labels, weights=weights)["loss"].backward()
    for name, param in model.named_parameters():
        if name in grads[0]:
            expected = (2.0 * grads[0][name] - 0.5 * grads[1][name]) / 2  # mean over both rows' tokens
            assert torch.allclose(param.grad, expected, atol=1e-5), name


def test_global_weights_keep_the_size_of_the_difference():
    import train_lora

    runs = [{"group": "a", "reward": 0.08}, {"group": "a", "reward": 0.10},
            {"group": "b", "reward": 0.0}, {"group": "b", "reward": 0.9}]  # fmt: skip
    train_lora.global_weights(runs)
    near_tie, clear = abs(runs[0]["weight"]), abs(runs[3]["weight"])
    assert near_tie < 0.05 and clear > 1.0
    assert runs[2]["weight"] == -runs[3]["weight"]


def test_dataset_items_survive_the_trainer_column_filter():
    """Trainer keeps only keys that forward() accepts; a dropped weight means plain imitation
    (this is what made the first two RL runs lower the loss on bad runs too)."""
    import inspect

    import train_lora

    item = train_lora.Sequences([{"input_ids": [1, 2], "labels": [1, 2], "weight": -0.5}])[0]
    accepted = set(inspect.signature(train_lora.SparseLoss.forward).parameters)
    assert set(item) <= accepted
    assert train_lora.collate([item])["weights"].tolist() == [-0.5]
