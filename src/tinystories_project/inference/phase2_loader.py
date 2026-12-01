from transformers import AutoConfig, AutoModelForCausalLM

from tinystories_project.training.modern_transformer import (
    ModernTransformerConfig,
    ModernTransformerForCausalLM
)

from tinystories_project.training.mingru import (
    MinGRUConfig,
    MinGRUForCausalLM
)

from tinystories_project.inference.loader import load_causal_lm


# Register our custom architectures with Hugging Face
AutoConfig.register(
    ModernTransformerConfig.model_type,
    ModernTransformerConfig
)

AutoModelForCausalLM.register(
    ModernTransformerConfig,
    ModernTransformerForCausalLM
)

AutoConfig.register(
    MinGRUConfig.model_type,
    MinGRUConfig
)

AutoModelForCausalLM.register(
    MinGRUConfig,
    MinGRUForCausalLM
)


# Load a Phase 2 checkpoint using the shared loader
def load_phase2_model(model_dir, device="auto"):
    return load_causal_lm(
        model_id=str(model_dir),
        device=device
    )
