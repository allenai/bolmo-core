import pytest
import torch

pytest.importorskip("xlstm")

from olmo_core.nn.bolmo.hf import BolmoConfig, BolmoForCausalLM
from olmo_core.nn.bolmo.hf.utils_bolmo import MaskState


@pytest.mark.parametrize("with_byte_mask", [False, True])
@torch.no_grad()
def test_batched_patch_padding(monkeypatch, with_byte_mask):
    # Exercise the native xLSTM backend without requiring a CUDA kernel.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.manual_seed(7)
    config = BolmoConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_local_heads=4,
        num_local_decoder_layers=1,
        local_intermediate_size=128,
        add_expanded_embeddings=False,
        layer_types=["full_attention", "full_attention"],
        sliding_window=None,
        attn_implementation="eager",
    )
    model = BolmoForCausalLM(config).eval()
    ids = torch.arange(4, 20).view(2, 8)
    # Equal byte lengths, but the first row only has two patches instead of five.
    boundaries = torch.tensor(
        [[1, 0, 0, 0, 1, 0, 0, 0], [1, 1, 0, 1, 1, 1, 0, 0]], dtype=torch.bool
    )

    def run(inputs, mask):
        batch = inputs.size(0)
        model.model.local_encoder.prepare_inference_cache(batch)
        model.model.local_decoder.prepare_inference_cache(batch)
        pad_state = MaskState(torch.zeros(batch, dtype=torch.bool))
        prefill = model(
            input_ids=inputs,
            attention_mask=torch.ones_like(inputs) if with_byte_mask else None,
            boundary_mask=mask,
            boundary_state=MaskState(mask[:, -1].clone()),
            pad_state=pad_state,
            use_cache=True,
        )
        step = model(
            input_ids=torch.full((batch, 1), 24),
            boundary_state=MaskState(torch.ones(batch, dtype=torch.bool)),
            pad_state=pad_state,
            past_key_values=prefill.past_key_values,
            use_cache=True,
        )
        model.model.local_encoder.free_inference_cache()
        model.model.local_decoder.free_inference_cache()
        return torch.cat((prefill.logits, step.logits), dim=1)

    batched = run(ids, boundaries)
    for i in range(len(ids)):
        single = run(ids[i : i + 1], boundaries[i : i + 1])
        torch.testing.assert_close(batched[i], single[0], atol=1e-5, rtol=1e-5)
