"""In-process inference with Hugging Face transformers.

Responses have the same shape as an OpenAI-compatible server's, so the runner's
records and resume logic stay unchanged. torch and transformers are imported
inside the class, so this module imports (and its helpers test) without a GPU.
"""

from presup_maptask.runner import PROBE_TOP_LOGPROBS, REPLY_MAX_TOKENS, Task


def chat_messages(task: Task) -> list[dict]:
    """One user turn: the map image first, then the prompt text (as in prompts v1)."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "path": str(task.image)},
                {"type": "text", "text": task.text},
            ],
        }
    ]


def max_new_tokens(kind: str) -> int:
    return 1 if kind == "probe" else REPLY_MAX_TOKENS


class TransformersBackend:
    """Loads one model once; calling it with a Task returns a server-style response."""

    def __init__(
        self,
        hf_id: str,
        revision: str | None,
        auto_class: str,
        chat_template_kwargs: dict | None = None,
    ) -> None:
        import torch
        import transformers

        self.torch = torch
        self.template_kwargs = chat_template_kwargs or {}
        self.processor = transformers.AutoProcessor.from_pretrained(hf_id, revision=revision)
        model_class = getattr(transformers, auto_class)
        self.model = model_class.from_pretrained(
            hf_id, revision=revision, dtype=torch.bfloat16, device_map="cuda"
        ).eval()

    def __call__(self, task: Task) -> dict:
        torch = self.torch
        inputs = self.processor.apply_chat_template(
            chat_messages(task),
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            **self.template_kwargs,
        ).to(self.model.device)
        n_prompt = inputs["input_ids"].shape[1]
        limit = max_new_tokens(task.kind)
        with torch.inference_mode():
            out = self.model.generate(
                **inputs,
                max_new_tokens=limit,
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True,
            )
        new_ids = out.sequences[0, n_prompt:]
        choice = {
            "message": {
                "content": self.processor.decode(new_ids, skip_special_tokens=True).strip()
            },
            "finish_reason": "length" if len(new_ids) >= limit else "stop",
        }
        if task.kind == "probe":
            logprobs = torch.log_softmax(out.scores[0][0].float(), dim=-1)
            values, ids = torch.topk(logprobs, PROBE_TOP_LOGPROBS)
            decode = self.processor.tokenizer.decode
            choice["logprobs"] = {
                "content": [
                    {
                        "top_logprobs": [
                            {"token": decode([i]), "logprob": v}
                            for v, i in zip(values.tolist(), ids.tolist(), strict=True)
                        ]
                    }
                ]
            }
        usage = {"prompt_tokens": int(n_prompt), "completion_tokens": len(new_ids)}
        return {"choices": [choice], "usage": usage}
