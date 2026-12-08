import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

# Normalizes hidden activations using their root mean square instead of mean and variance, with a learnable scaling weight
class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()

        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x):
        rms = torch.sqrt(
            x.float().pow(2).mean(dim=-1, keepdim=True)
            + self.eps
        )

        normalized = (x.float() / rms).to(x.dtype)

        return normalized * self.weight

# Gated feedforward network that uses GELU to control the information passed through the intermediate representation
class GEGLU(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()

        self.gate_proj = nn.Linear(
            hidden_size, intermediate_size, bias=False
        )

        self.up_proj = nn.Linear(
            hidden_size, intermediate_size, bias=False
        )

        self.down_proj = nn.Linear(
            intermediate_size, hidden_size, bias=False
        )

    def forward(self, x):
        gate = F.gelu(self.gate_proj(x))
        value = self.up_proj(x)

        return self.down_proj(gate * value)

# Computes position-dependent rotation frequencies and their sine and cosine values for rotary position embeddings
class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, base=10000):
        super().__init__()

        assert head_dim % 2 == 0

        inv_freq = 1.0 / (
            base ** (
                torch.arange(0, head_dim, 2).float()
                / head_dim
            )
        )

        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x):
        seq_len = x.shape[-2]

        positions = torch.arange(
            seq_len, device=x.device
        ).float()

        angles = torch.outer(
            positions, self.inv_freq
        )

        cos = angles.cos().to(x.dtype)
        sin = angles.sin().to(x.dtype)

        return cos, sin

# Rotates pairs of features in the query or key vectors to incorporate token position into the attention mechanism
def apply_rotary_embedding(x, cos, sin):
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]

    rotated_even = x_even * cos - x_odd * sin
    rotated_odd = x_even * sin + x_odd * cos

    return torch.stack(
        (rotated_even, rotated_odd), dim=-1
    ).flatten(-2)

"""
Implements causal grouped-query attention with RoPE.
Multiple query heads share key and value heads to reduce
the number of attention projection parameters.
"""
class GroupedQueryAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, num_kv_heads):
        super().__init__()

        assert hidden_size % num_heads == 0
        assert num_heads % num_kv_heads == 0

        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads
        self.num_groups = num_heads // num_kv_heads

        self.q_proj = nn.Linear(
            hidden_size,
            num_heads * self.head_dim,
            bias=False
        )

        self.k_proj = nn.Linear(
            hidden_size,
            num_kv_heads * self.head_dim,
            bias=False
        )

        self.v_proj = nn.Linear(
            hidden_size,
            num_kv_heads * self.head_dim,
            bias=False
        )

        self.o_proj = nn.Linear(
            hidden_size, hidden_size, bias=False
        )

        self.rotary = RotaryEmbedding(self.head_dim)

    def forward(self, x):
        batch_size, seq_len, hidden_size = x.shape

        q = self.q_proj(x).view(
            batch_size, seq_len,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        k = self.k_proj(x).view(
            batch_size, seq_len,
            self.num_kv_heads, self.head_dim
        ).transpose(1, 2)

        v = self.v_proj(x).view(
            batch_size, seq_len,
            self.num_kv_heads, self.head_dim
        ).transpose(1, 2)

        # Apply rotary position embeddings
        cos, sin = self.rotary(q)

        q = apply_rotary_embedding(q, cos, sin)
        k = apply_rotary_embedding(k, cos, sin)

        # Share key/value heads across query heads
        k = k.repeat_interleave(self.num_groups, dim=1)
        v = v.repeat_interleave(self.num_groups, dim=1)

        # Causal scaled dot-product attention
        attention = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True
        )

        attention = attention.transpose(1, 2)
        attention = attention.contiguous().view(
            batch_size, seq_len, hidden_size
        )

        return self.o_proj(attention)

"""
Combines RMSNorm, grouped-query attention with RoPE
and GEGLU into a pre-normalized transformer block
with residual connections
"""
class ModernTransformerBlock(nn.Module):
    def __init__(
        self,
        hidden_size,
        num_heads,
        num_kv_heads,
        intermediate_size
    ):
        super().__init__()

        self.attn_norm = RMSNorm(hidden_size)

        self.attention = GroupedQueryAttention(
            hidden_size,
            num_heads,
            num_kv_heads
        )

        self.ffn_norm = RMSNorm(hidden_size)

        self.ffn = GEGLU(
            hidden_size,
            intermediate_size
        )

    def forward(self, x):
        x = x + self.attention(self.attn_norm(x))

        x = x + self.ffn(self.ffn_norm(x))

        return x

# Stores the model architecture and hyperparameters for model initialization, serialization, and reloading
class ModernTransformerConfig(PretrainedConfig):
    model_type = "modern_transformer"

    def __init__(
        self,
        vocab_size=50257,
        hidden_size=256,
        num_layers=6,
        num_heads=4,
        num_kv_heads=2,
        intermediate_size=768,
        max_position_embeddings=256,
        initializer_range=0.02,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range

# Complete autoregressive language model that stacks modernized transformer blocks and predicts the next token
class ModernTransformerForCausalLM(PreTrainedModel):
    config_class = ModernTransformerConfig
    _tied_weights_keys = {"lm_head.weight": "embed_tokens.weight"}

    def __init__(self, config):
        super().__init__(config)

        self.embed_tokens = nn.Embedding(
            config.vocab_size,
            config.hidden_size
        )

        self.layers = nn.ModuleList([
            ModernTransformerBlock(
                config.hidden_size,
                config.num_heads,
                config.num_kv_heads,
                config.intermediate_size
            )
            for _ in range(config.num_layers)
        ])

        self.final_norm = RMSNorm(config.hidden_size)

        self.lm_head = nn.Linear(
            config.hidden_size,
            config.vocab_size,
            bias=False
        )

        self.post_init()

    # Initialize linear and embedding weights from a normal distribution
    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=self.config.initializer_range
            )

    # Embedding accessors used by Hugging Face for weight tying
    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = value

    # Assumes unpadded sequences and does not use a KV cache
    def forward(
        self,
        input_ids,
        attention_mask=None,
        labels=None,
        **kwargs
    ):
        x = self.embed_tokens(input_ids)

        for layer in self.layers:
            x = layer(x)

        x = self.final_norm(x)

        logits = self.lm_head(x)

        loss = None

        # Shift predictions and labels for next-token prediction
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()

            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100
            )

        return CausalLMOutput(
            loss=loss,
            logits=logits
        )
