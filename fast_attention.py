"""Attention for decoding steps that need a mask, without copying the KV cache.

Qwen3-1.7B has 16 query heads but only 8 key/value heads: query heads 2i and 2i+1 share KV head i
(grouped-query attention, GQA). Hugging Face's "sdpa" attention can only use PyTorch's GQA support when
there is no attention mask. With a mask it calls repeat_kv(), which copies the whole KV cache of every
layer so that each query head gets its own copy, on every forward pass. A mask is needed whenever

  * the pass has more than one new token (verifying k drafted tokens: q = k + 1), or
  * any row of the batch is padded (left padding of prompts of different lengths).

"sdpa_fold" avoids the copy by folding the query heads of a group into the query-length dimension:
  query (B, 16, q, D) -> (B, 8, 2q, D)    rows of KV head i: query head 2i (q rows), then head 2i+1
  mask  (B, 1, q, kv) -> (B, 1, 2q, kv)   the same mask rows for both heads of the group
then runs one ordinary masked attention against the 8 KV heads and unfolds the result. Every query
row sees exactly the keys, values and mask it saw before, so the output is the same attention (up to
floating-point summation order); only the copy disappears. Passes without a mask, and long passes
(prefill), go to the unchanged "sdpa" function.

    import fast_attention
    fast_attention.use(model, "sdpa_fold")    # or "sdpa" for Hugging Face's default
"""
import torch.nn.functional as F
from transformers.integrations.sdpa_attention import sdpa_attention_forward

FOLD_MAX_Q = 64  # fold decoding / verification passes; prefill keeps the default path
# Below this batch size the copy is small and the fold's few extra operations per layer cost more than they
# save (measured: +2-3% at batch 1 and 4, -21% to -41% at batch 16 and 64), so small batches keep the default.
FOLD_MIN_BATCH = 8

IMPLS = ("sdpa", "sdpa_fold", "nomask")


def sdpa_fold_forward(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
    groups = getattr(module, "num_key_value_groups", 1)
    B, H, q, D = query.shape
    if (groups == 1 or attention_mask is None or q > FOLD_MAX_Q or B < FOLD_MIN_BATCH or attention_mask.dim() != 4
            or attention_mask.shape[1] != 1 or kwargs.get("position_bias") is not None):
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling,
                                      is_causal=is_causal, **kwargs)
    Hkv, kv = key.shape[1], key.shape[2]
    qf = query.reshape(B, Hkv, groups * q, D)  # query head h = kv_head * groups + g, as in repeat_kv
    mb = attention_mask.shape[0]
    mf = attention_mask[:, :, None].expand(mb, 1, groups, q, attention_mask.shape[-1]).reshape(mb, 1, groups * q, -1)
    out = F.scaled_dot_product_attention(qf, key, value, attn_mask=mf[..., :kv], dropout_p=dropout, scale=scaling)
    return out.reshape(B, H, q, D).transpose(1, 2).contiguous(), None


def nomask_forward(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
    """TIMING ONLY, NOT CORRECT: ignores the mask, so padded rows and later drafted tokens are visible.
    It is the cost floor: PyTorch's GQA attention with no mask and no copy, the path a single
    unpadded decoding step gets."""
    out = F.scaled_dot_product_attention(query, key, value, dropout_p=dropout, scale=scaling, is_causal=False,
                                         enable_gqa=key.shape[1] != query.shape[1])
    return out.transpose(1, 2).contiguous(), None


def register():
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

    # same masks as "sdpa", including skipping the mask for one unpadded token
    for name, fn in (("sdpa_fold", sdpa_fold_forward), ("nomask", nomask_forward)):
        AttentionInterface.register(name, fn)
        AttentionMaskInterface.register(name, sdpa_mask)


def use(model, impl):
    """Switch a loaded model's attention implementation ("sdpa", "sdpa_fold" or "nomask")."""
    if impl not in IMPLS:
        raise ValueError(f"unknown attention implementation {impl!r}; choose from {IMPLS}")
    register()
    model.set_attn_implementation(impl)
    if model.config._attn_implementation != impl:
        raise RuntimeError(f"could not switch attention to {impl!r} (model reports {model.config._attn_implementation!r})")
