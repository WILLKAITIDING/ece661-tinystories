from transformers import GPTNeoConfig, GPTNeoForCausalLM
from tinystories_project.inference.loader import count_parameters


def build_gpt_neo(
    vocab_size=50257,
    hidden_size=256,
    num_layers=6,
    num_heads=4,
    block_size=256,
    eos_token_id=50256
):
    config = GPTNeoConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size, # Dimension of each token's internal representation
        num_layers=num_layers, # Number of Transformer blocks
        num_heads=num_heads, # Number of attention heads per block
        intermediate_size=4 * hidden_size, # Hidden dimension inside the feedforward network
        max_position_embeddings=block_size, # Maximum supported sequence length
        attention_types=[[["global"], num_layers]], # Specifies the attention pattern - global for simplicity
        bos_token_id=eos_token_id, # Beginning of story token
        eos_token_id=eos_token_id, # End of story token
        pad_token_id=eos_token_id,
        tie_word_embeddings=True, # Shares weights between the input token embeddings and output prediction layer
        use_cache=False # Disables the generation cache, which isn't needed during training
    )

    model = GPTNeoForCausalLM(config)

    return model
