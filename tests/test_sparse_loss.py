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
