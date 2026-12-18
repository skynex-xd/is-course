from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
MODEL_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
SNAPSHOT = (
    Path(__file__).resolve().parents[1] / "models" / "hub"
    / "models--Qwen--Qwen2.5-7B-Instruct" / "snapshots" / MODEL_REVISION
)


class LLM:
    def __init__(self, model_name=MODEL_NAME):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Local Qwen inference requires a CUDA GPU with BF16 support.")
        source = model_name
        offline = {"local_files_only": True, "trust_remote_code": False}
        if model_name == MODEL_NAME:
            if SNAPSHOT.is_dir():
                source = str(SNAPSHOT)
            else:
                offline["revision"] = MODEL_REVISION
        self.tokenizer = AutoTokenizer.from_pretrained(source, **offline)
        self.model = AutoModelForCausalLM.from_pretrained(
            source,
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            use_kernels=False,
            use_safetensors=True,
            **offline,
        )
        self.model.eval()

    @torch.inference_mode()
    def generate(self, messages, max_new_tokens=128):
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        ).to(self.model.device)

        output = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False
        )

        tokens = output[0, inputs["input_ids"].shape[1]:]

        return self.tokenizer.decode(
            tokens,
            skip_special_tokens=True
        )
