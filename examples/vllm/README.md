# Example: serving an edit on vLLM

`edit_export_lora` writes a PEFT LoRA adapter (exact for rank-1 edits) that vLLM can load at runtime; `edit_export`
writes the dense diffs, which `vllm_eval.py push` adds to a running vLLM server's weights through a worker extension and
then restores bit-exactly.

- `vllm_eval.py` (standard library only for `run` / `push`, so it runs from the vLLM environment): loads adapters via
  `/v1/load_lora_adapter`, evaluates base / edit / control prompts and reports loop / length / exact-match rates with
  paired bootstrap CIs. `make-prompts` writes the gate's built-in side-check prompts plus, with `--items`, your own task prompts, and needs `interpctl`.
- `vllm_push_ext.py`: the worker extension (`--worker-extension-cls vllm_push_ext.LabPushExtension`, server started with
  `VLLM_SERVER_DEV_MODE=1` and this directory on `PYTHONPATH`).

Start the server in its own environment (vLLM pins its own torch), e.g.

    VLLM_ALLOW_RUNTIME_LORA_UPDATING=True vllm serve <model> --served-model-name <name> \
        --enable-lora --max-lora-rank <r from the export's vllm_flags> --max-loras 4 --max-cpu-loras 4

Tested against vLLM 0.30.0 (tensor parallel 1 and 2).
