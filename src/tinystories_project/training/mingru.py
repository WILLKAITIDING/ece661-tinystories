import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

from tinystories_project.training.modern_transformer import RMSNorm

# Positive-valued activation for the log-space minGRU
def g(x):
    return torch.where(
        x >= 0,
        x + 0.5,
        torch.sigmoid(x)
    )


# Computes log(g(x)) in a numerically stable manner
def log_g(x):
    return torch.where(
        x >= 0,
        (F.relu(x) + 0.5).log(),
        -F.softplus(-x)
    )


# Computes the recurrent hidden states in parallel using cumulative sums in log space
def parallel_scan(log_a, log_b):
    a_star = torch.cumsum(log_a, dim=1)

    log_h = a_star + torch.logcumsumexp(
        log_b - a_star,
        dim=1
    )

    return log_h.exp()

class MinGRU(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()

        self.gate_proj = nn.Linear(
            hidden_size, hidden_size
        )

        self.hidden_proj = nn.Linear(
            hidden_size, hidden_size
        )

    def forward(self, x):
        gate = self.gate_proj(x)
        candidate = self.hidden_proj(x)

        # log(1 - sigmoid(gate))
        log_a = -F.softplus(gate.float())

        # log(sigmoid(gate))
        log_z = -F.softplus(-gate.float())

        # log(z * candidate)
        log_b = log_z + log_g(candidate.float())

        # Compute all recurrent hidden states
        h = parallel_scan(log_a, log_b)

        return h.to(x.dtype)

# Recurrent block with pre-normalization and a residual connection
class MinGRUBlock(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()

        self.norm = RMSNorm(hidden_size)
        self.mingru = MinGRU(hidden_size)

    def forward(self, x):
        x = x + self.mingru(self.norm(x))
        return x

# Stores the architectural configuration of the minGRU language model
class MinGRUConfig(PretrainedConfig):
    model_type = "mingru"

    def __init__(
        self,
        vocab_size=50257,
        hidden_size=512,
        num_layers=9,
        tie_word_embeddings=True,
        **kwargs
    ):
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            **kwargs
        )

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

# Complete minGRU language model for next-token prediction
class MinGRUForCausalLM(PreTrainedModel):
    config_class = MinGRUConfig
    _tied_weights_keys = {"lm_head.weight": "embed_tokens.weight"}

    def __init__(self, config):
        super().__init__(config)

        self.embed_tokens = nn.Embedding(
            config.vocab_size,
            config.hidden_size
        )

        self.layers = nn.ModuleList([
            MinGRUBlock(config.hidden_size)
            for _ in range(config.num_layers)
        ])

        self.final_norm = RMSNorm(config.hidden_size)

        self.lm_head = nn.Linear(
            config.hidden_size,
            config.vocab_size,
            bias=False
        )

        self.post_init()

    # Provides access to the input token embeddings
    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    # Provides access to the output vocabulary projection
    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = value

    # Processes input tokens and computes next-token prediction loss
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
