# Copyright (c) ModelScope Contributors. All rights reserved.
"""Cross-family train/infer consistency for the generic ``llm`` bridge (Qwen3 dense/MoE + Llama dense).

Guards the two invariants a Megatron-trained checkpoint relies on when vLLM/Transformers later
serve its export: (1) HF -> mcore forward logits match the HF reference on the same weights, and
(2) the mcore -> HF export returns every original tensor bit-for-bit under the original key names.
Only the newest families (glm5_next / mimo_v2) had these checks; the generic LLM path every plain
Qwen/Llama-family model uses did not.
"""
import os
import uuid
from contextlib import contextmanager

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


@contextmanager
def _parallel_context(tp=1):
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    torch.cuda.set_device(local_rank)
    created_group = False
    if not dist.is_initialized():
        init_method = f'file:///tmp/mcore-parity-{uuid.uuid4().hex}'
        dist.init_process_group('nccl', init_method=init_method, rank=0, world_size=1)
        created_group = True
    already_initialized = parallel_state.model_parallel_is_initialized()
    if not already_initialized:
        parallel_state.initialize_model_parallel(tensor_model_parallel_size=tp)
        model_parallel_cuda_manual_seed(123)
    try:
        yield
    finally:
        if not already_initialized:
            parallel_state.destroy_model_parallel()
        if created_group and dist.is_initialized():
            dist.destroy_process_group()


def _hf_config(model_type):
    from transformers import LlamaConfig, Qwen3Config, Qwen3MoeConfig

    common = dict(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        tie_word_embeddings=False,
        attention_bias=False,
        rms_norm_eps=1e-6,
        bos_token_id=1,
        eos_token_id=2,
    )
    if model_type == 'qwen3':
        return Qwen3Config(**common)
    if model_type == 'llama':
        return LlamaConfig(**common)
    return Qwen3MoeConfig(**common, moe_intermediate_size=32, num_experts=4, num_experts_per_tok=2,
                          decoder_sparse_step=1)


def _build_models(model_type, dtype, checkpoint_dir):
    from transformers import AutoModelForCausalLM

    from mcore_bridge.config import ModelConfig
    from mcore_bridge.config.parser import hf_to_mcore_config
    from mcore_bridge.model.register import get_mcore_model

    hf_config = _hf_config(model_type)
    torch.manual_seed(17)
    hf_model = AutoModelForCausalLM.from_config(hf_config).to(dtype).cuda().eval()
    hf_model.save_pretrained(checkpoint_dir)

    values = hf_to_mcore_config(hf_config)
    values.update(
        params_dtype=dtype,
        pipeline_dtype=dtype,
        bf16=dtype == torch.bfloat16,
        perform_initialization=True,
        use_cpu_initialization=False,
        overlap_p2p_comm=False,
    )
    mcore_config = ModelConfig(**values)
    mcore_model = get_mcore_model(mcore_config)[0].cuda().eval()
    mcore_config.bridge.load_weights([mcore_model], str(checkpoint_dir))
    return hf_model, mcore_config, mcore_model


def _inputs(batch=2, sequence=5):
    generator = torch.Generator(device='cuda').manual_seed(23)
    input_ids = torch.randint(1, 120, (batch, sequence), device='cuda', generator=generator)
    position_ids = torch.arange(sequence, device='cuda').unsqueeze(0).expand(batch, -1)
    return input_ids, position_ids


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16], ids=['fp32', 'bf16'])
@pytest.mark.parametrize('model_type', ['qwen3', 'qwen3_moe', 'llama'])
def test_hf_to_mcore_forward_logits_match_hf(model_type, dtype, tmp_path):
    """The mcore model loaded through the bridge must reproduce the HF logits on the same weights."""
    with _parallel_context():
        hf_model, config, mcore_model = _build_models(model_type, dtype, tmp_path)
        input_ids, position_ids = _inputs()
        with torch.no_grad():
            expected = hf_model(input_ids=input_ids).logits
            actual = mcore_model(input_ids, position_ids, None)
        atol, rtol = (1e-3, 1e-3) if dtype == torch.float32 else (5e-3, 1e-2)
        torch.testing.assert_close(actual.float(), expected.float(), atol=atol, rtol=rtol)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16], ids=['fp32', 'bf16'])
@pytest.mark.parametrize('model_type', ['qwen3', 'qwen3_moe', 'llama'])
def test_hf_to_mcore_to_hf_roundtrip_is_bit_exact(model_type, dtype, tmp_path):
    """Every tensor exported from mcore must match the source HF checkpoint bit-for-bit under its
    original key; a lost/renamed/narrowed tensor would otherwise be served silently by vLLM."""
    with _parallel_context():
        hf_model, config, mcore_model = _build_models(model_type, dtype, tmp_path)
        exported = dict(config.bridge.export_weights([mcore_model], target_device='cpu', disable_tqdm=True))
        # Compare against the on-disk checkpoint (the layout vLLM loads), not the runtime state_dict:
        # transformers 5.x rewrites MoE experts into the packed gate_up_proj/down_proj form at load.
        from safetensors.torch import load_file

        source = load_file(str(tmp_path / 'model.safetensors'))
        assert set(exported) == set(source), (
            f'dropped={sorted(set(source) - set(exported))[:5]} extra={sorted(set(exported) - set(source))[:5]}')
        for key, original in source.items():
            actual = exported[key]
            assert actual.shape == original.shape, f'{key}: {actual.shape} != {original.shape}'
            assert actual.dtype == original.dtype, f'{key}: {actual.dtype} != {original.dtype}'
            torch.testing.assert_close(actual.cpu(), original.cpu(), atol=0, rtol=0)

def _tp2_parity_worker(rank, init_file, ckpt_dir, model_type):
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from transformers import AutoModelForCausalLM

    from mcore_bridge.config import ModelConfig
    from mcore_bridge.config.parser import hf_to_mcore_config
    from mcore_bridge.model.register import get_mcore_model

    import mcore_bridge  # noqa: F401

    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', init_method=f'file://{init_file}', rank=rank, world_size=2)
    try:
        parallel_state.initialize_model_parallel(tensor_model_parallel_size=2)
        model_parallel_cuda_manual_seed(123)
        hf_config = _hf_config(model_type)
        torch.manual_seed(17)
        hf_model = AutoModelForCausalLM.from_config(hf_config).float().cuda().eval()
        if rank == 0:
            os.makedirs(ckpt_dir, exist_ok=True)
            hf_model.save_pretrained(ckpt_dir)
        dist.barrier()
        values = hf_to_mcore_config(hf_config)
        values.update(
            params_dtype=torch.float32,
            pipeline_dtype=torch.float32,
            bf16=False,
            perform_initialization=True,
            use_cpu_initialization=False,
            overlap_p2p_comm=False,
            tensor_model_parallel_size=2,
        )
        mcore_config = ModelConfig(**values)
        mcore_model = get_mcore_model(mcore_config)[0].cuda().eval()
        mcore_config.bridge.load_weights([mcore_model], ckpt_dir)
        input_ids, position_ids = _inputs()
        with torch.no_grad():
            expected = hf_model(input_ids=input_ids).logits
            actual = mcore_model(input_ids, position_ids, None, runtime_gather_output=True)
        torch.testing.assert_close(actual.float(), expected.float(), atol=1e-3, rtol=1e-3)
        exported = dict(mcore_config.bridge.export_weights([mcore_model], target_device='cpu', disable_tqdm=True))
        from safetensors.torch import load_file

        source = load_file(os.path.join(ckpt_dir, 'model.safetensors'))
        assert set(exported) == set(source), (
            f'dropped={sorted(set(source) - set(exported))[:5]} extra={sorted(set(exported) - set(source))[:5]}')
        for key, original in source.items():
            value = exported[key]
            assert value.shape == original.shape, f'{key}: {value.shape} != {original.shape}'
            assert value.dtype == original.dtype, f'{key}: {value.dtype} != {original.dtype}'
            torch.testing.assert_close(value.cpu(), original.cpu(), atol=0, rtol=0)
    finally:
        if parallel_state.model_parallel_is_initialized():
            parallel_state.destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.accel(2)
@pytest.mark.parametrize('model_type', ['qwen3', 'llama'])
def test_hf_to_mcore_tp2_forward_and_roundtrip(model_type, tmp_path):
    """TP=2 shards the model across ranks; gathered logits and the merged export must still match HF."""
    init_file = str(tmp_path / 'tp2_init')
    mp.spawn(_tp2_parity_worker, args=(init_file, str(tmp_path / 'ckpt'), model_type), nprocs=2, join=True)
