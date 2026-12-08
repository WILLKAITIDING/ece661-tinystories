import torch
import torch.nn.functional as F

from typing import Sequence

from tinystories_project.inference.interface import (
    GeneratedText,
    GenerationParams,
    ModelMetadata
)

from tinystories_project.inference.loader import ModelBundle

from tinystories_project.runtime import (
    batch_seed,
    seed_everything
)

from tinystories_project.inference.generate import HFTextGenerator

# Shared text generator for Phase 2 architectures
class Phase2TextGenerator(HFTextGenerator):
    def __init__(
        self,
        model,
        tokenizer,
        metadata=None,
        device=None,
        batch_size=1
    ):
        if batch_size != 1:
            raise ValueError("Phase 2 requires batch_size=1")

        super().__init__(
            model=model,
            tokenizer=tokenizer,
            metadata=metadata,
            device=device,
            batch_size=batch_size
        )

        self.model.eval()
    # Select the next token using the generation parameters
    def _select_next_token(self, logits, input_ids, params):

        # Apply repetition penalty to previously seen tokens
        if params.repetition_penalty != 1.0:
            seen_tokens = torch.unique(input_ids)
            scores = logits[:, seen_tokens]

            logits[:, seen_tokens] = torch.where(
                scores < 0,
                scores * params.repetition_penalty,
                scores / params.repetition_penalty
            )

        # Greedy decoding
        if not params.do_sample:
            return torch.argmax(logits, dim=-1, keepdim=True)

        # Temperature scaling
        logits = logits / params.temperature

        # Top-k filtering
        if params.top_k is not None and params.top_k > 0:
            k = min(params.top_k, logits.shape[-1])
            threshold = torch.topk(logits, k).values[:, -1:]

            logits = logits.masked_fill(
                logits < threshold,
                float("-inf")
            )

        # Top-p filtering
        if params.top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(
                logits, descending=True, dim=-1
            )

            cumulative_probs = torch.cumsum(
                F.softmax(sorted_logits, dim=-1),
                dim=-1
            )

            remove = cumulative_probs > params.top_p
            remove[:, 1:] = remove[:, :-1].clone()
            remove[:, 0] = False

            sorted_logits = sorted_logits.masked_fill(
                remove, float("-inf")
            )

            logits = logits.scatter(
                -1, sorted_indices, sorted_logits
            )

        # Sample the next token
        probabilities = F.softmax(logits, dim=-1)

        return torch.multinomial(probabilities, num_samples=1)

    # Generate a single completion autoregressively
    @torch.no_grad()
    def _generate_one(self, input_ids, params):
        generated = input_ids.clone()
        prompt_len = input_ids.shape[1]

        eos_id = self.tokenizer.eos_token_id
        context_limit = getattr(
            self.model.config,
            "max_position_embeddings",
            256
        )

        for _ in range(params.max_new_tokens):

            # Stop at the context limit
            if generated.shape[1] >= context_limit:
                break

            # Forward pass through the model
            output = self.model(input_ids=generated)

            # Extract predictions for the next token
            logits = output.logits[:, -1, :]

            next_token = self._select_next_token(
                logits, generated, params
            )

            # Append the selected token
            generated = torch.cat(
                [generated, next_token], dim=1
            )

            # Stop if the model generates EOS
            if next_token.item() == eos_id:
                break

        # Return only the newly generated tokens
        return generated[0, prompt_len:]

    # Generate completions in Will's evaluation format
    def _generate_batch(self, prompts, params, offset, seed):
        results = []

        for prompt_pos, prompt in enumerate(prompts):

            encoded = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=False
            ).to(self._device)

            input_ids = encoded["input_ids"]
            prompt_len = input_ids.shape[1]

            context_limit = getattr(
                self.model.config,
                "max_position_embeddings",
                256
            )

            if prompt_len == 0 or prompt_len >= context_limit:
                raise ValueError(
                    f"Invalid prompt length: {prompt_len}"
                )

            for sample_index in range(params.num_return_sequences):

                token_ids = self._generate_one(
                    input_ids, params
                )

                completion, n_new, finish_reason = (
                    self._decode_completion(token_ids)
                )

                results.append(
                    GeneratedText(
                        prompt=prompt,
                        completion=completion,
                        prompt_index=offset + prompt_pos,
                        sample_index=sample_index,
                        seed=seed,
                        n_prompt_tokens=prompt_len,
                        n_new_tokens=n_new,
                        finish_reason=finish_reason
                    )
                )

        return results
