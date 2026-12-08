# Using your own model with the evaluation pipeline

You shouldn't need to rewrite any evaluation code. Implement one class with a
`metadata` property and a `generate` method. The protocol is in
`src/tinystories_project/inference/interface.py`; `inference/generate.py` is the
Hugging Face version to copy the shape of.

```python
from tinystories_project.inference.interface import GeneratedText, ModelMetadata
from tinystories_project.evaluation import load_prompt_set, run_prompt_set
from tinystories_project.records import write_jsonl

class MyGenerator:
    @property
    def metadata(self):
        return ModelMetadata(model_id="my-org/my-model", architecture="MinGRU",
                             source="custom", n_parameters_total=5_000_000,
                             n_parameters_non_embedding=2_000_000,
                             n_layers=4, hidden_size=256)

    def generate(self, prompts, params, seed=None):
        out = []
        for i, prompt in enumerate(prompts):
            for s in range(params.num_return_sequences):
                text = my_sampling_loop(prompt, params)   # your code
                out.append(GeneratedText(
                    prompt=prompt, completion=text,   # new text only, don't echo the prompt
                    prompt_index=i, sample_index=s, seed=seed,
                    n_new_tokens=..., finish_reason="eos"))
        return out

prompts = load_prompt_set("data/prompts/paper_figures_9_11.json")
records = run_prompt_set(MyGenerator(), prompts, protocol="A_greedy",
                         run_id="my-model-001", seed=42)
write_jsonl(records, "results/task2/A_greedy/my-model__paper_figures_9_11.jsonl")
```

`python scripts/make_task2_tables.py` then picks your model up automatically.
This path is tested with a dummy model. Things to know:

- You show up in the comparison tables immediately, but the **accuracy** tables
  need labels. The script writes `annotation_template.csv` with your rows blank;
  fill in `label` (`correct`/`partial`/`incorrect`) and pass your file with
  `--annotations your_labels.csv` to keep it separate from ours.
- If your model loads with `AutoModelForCausalLM.from_pretrained`, skip all of
  this and just put the **local path** as `model_id` in `configs/task2.yaml`.
  Tested too.
- `run_task3.py` only loads Hugging Face checkpoints, so a non-HF model has to
  generate its Task 3 completions in Python (same pattern) and write the JSONL
  into `results/task3/<split>/`. Adding a model invalidates the corpus-scan
  cache, so the next `make_task3_tables.py` takes ~10 minutes again.
- Task 4's dry run accepts anything in `results/task3/`, filtered with `--models`.

## Other languages

Most of the pipeline is language-neutral: the interface, loader, records
(JSONL uses `ensure_ascii=False` and there's a test that Ge'ez survives a
round-trip), prompt loading, annotations, and the ROUGE formulas. Needing work:
the prompt files, the judge rubric and age buckets, the `auto_accept` keyword
lists, the reference corpus in `configs/task3.yaml`, and above all
`rouge.tokenize()` — it splits on `[^a-z0-9]+`, which deletes Ge'ez entirely, so
it needs a Unicode-aware version before any Amharic ROUGE number means anything.
The Phase 1 ROUGE numbers depend on the current behaviour, so add a new tokenizer
function instead of changing this one.
