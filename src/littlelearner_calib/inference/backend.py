"""Lazy GPU adapter. Importing the package and running mocks needs no ML dependencies."""

import math
from dataclasses import dataclass
from importlib import import_module
from typing import Any, Protocol


@dataclass(frozen=True)
class Generation:
    text: str
    tokens: int
    avg_logprob: float | None = None
    token_entropy: float | None = None
    msp: float | None = None
    margin: float | None = None
    trace: tuple[dict[str, float | int], ...] = ()


class Backend(Protocol):
    def generate(
        self, prompt: str, *, task: str, sample: bool, seed: int, max_new_tokens: int
    ) -> Generation: ...

    def candidates(self, prompt: str, labels: tuple[str, ...]) -> list[float]:
        """Joint log-likelihood of each full continuation label, in order."""
        ...


class HFBackend:
    """Frozen Qwen3 completion, one question at a time, no chat template."""

    def __init__(self, model_id: str, revision: str, device: str, local_files_only: bool) -> None:
        try:
            self.torch = import_module("torch")
            transformers = import_module("transformers")
        except ModuleNotFoundError as exc:
            raise RuntimeError("Install the GPU extra: uv sync --extra gpu") from exc
        self.device = device
        self.forward_calls = 0
        kwargs = {"revision": revision, "local_files_only": local_files_only, "trust_remote_code": False}
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_id, **kwargs)
        dtype = self.torch.float32
        if device.startswith("cuda"):
            dtype = self.torch.bfloat16 if self.torch.cuda.is_bf16_supported() else self.torch.float16
        self.model = transformers.AutoModelForCausalLM.from_pretrained(
            model_id, dtype=dtype, **kwargs
        ).to(device)
        self.model.eval().requires_grad_(False)
        self.context = int(self.model.config.max_position_embeddings)
        self.eos = self.tokenizer.eos_token_id
        if self.eos is None or self.eos != self.model.config.eos_token_id:
            raise ValueError("Tokenizer/model EOS mismatch")

    def _encode(self, text: str) -> list[int]:
        ids: list[int] = self.tokenizer.encode(text, add_special_tokens=False)
        if not ids or len(ids) > self.context:
            raise ValueError(f"Invalid prompt length {len(ids)} for context {self.context}")
        return ids

    def _inputs(self, ids: list[int]) -> Any:
        return self.torch.tensor([ids], dtype=self.torch.long, device=self.device)

    def candidates(self, prompt: str, labels: tuple[str, ...]) -> list[float]:
        """Teacher-force whole labels. Reuse a single forward for single-token labels."""
        ids = self._encode(prompt)
        targets: list[list[int]] = []
        for label in labels:
            full = self._encode(f"{prompt} {label}")
            if full[: len(ids)] != ids or len(full) <= len(ids):
                raise ValueError("Prompt / label token boundary changed; check the completion template")
            targets.append(full[len(ids) :])
        scores: list[float] = []
        with self.torch.inference_mode():
            if all(len(seq) == 1 for seq in targets):
                self.forward_calls += 1
                out = self.model(input_ids=self._inputs(ids), use_cache=False, logits_to_keep=1)
                logp = out.logits[0, -1].float().log_softmax(dim=-1)
                scores = logp[[seq[0] for seq in targets]].tolist()
            else:
                for seq in targets:
                    self.forward_calls += 1
                    out = self.model(
                        input_ids=self._inputs(ids + seq[:-1]),
                        use_cache=False,
                        logits_to_keep=len(seq),
                    )
                    logp = out.logits[0].float().log_softmax(dim=-1)
                    score = logp.gather(1, self._inputs(seq).T).sum()
                    scores.append(float(score.item()))
        return scores

    def generate(
        self, prompt: str, *, task: str, sample: bool, seed: int, max_new_tokens: int
    ) -> Generation:
        """Raw next-token distribution, no top-k/p filtering, stop on EOS or first line."""
        ids = self._encode(prompt)
        if max_new_tokens <= 0 or len(ids) + max_new_tokens > self.context:
            raise ValueError("Prompt and generation budget exceed context, or empty generation budget")
        torch = self.torch
        rng = torch.Generator(device=self.device).manual_seed(seed)
        inputs = self._inputs(ids)
        tokens: list[int] = []
        trace: list[dict[str, int | float]] = []
        text = ""
        cache = None
        with torch.inference_mode():
            for _ in range(max_new_tokens):
                self.forward_calls += 1
                out = self.model(
                    input_ids=inputs, use_cache=True, past_key_values=cache, logits_to_keep=1
                )
                cache = out.past_key_values
                logits = out.logits[0, -1].float()
                if sample:
                    choice = torch.multinomial(logits.softmax(dim=-1), 1, generator=rng)
                else:
                    choice = logits.argmax().view(1)
                token = int(choice.item())
                tokens.append(token)
                if token == self.eos:
                    break
                decoded = self.tokenizer.decode(tokens, clean_up_tokenization_spaces=False)
                line = decoded.replace("\r", "\n").partition("\n")[0]
                if not sample and task == "open" and line != text:
                    logp = logits.log_softmax(dim=-1)
                    probs = logp.exp()
                    top = probs.topk(2).values
                    stats = torch.stack(
                        (
                            logits[token],
                            logp[token],
                            -torch.special.xlogy(probs, probs).sum(),
                            top[0],
                            top[0] - top[1],
                        )
                    ).tolist()
                    if not all(math.isfinite(v) for v in stats):
                        raise ValueError("Non-finite generation statistics")
                    trace.append(
                        {
                            "token_id": token,
                            "logit": stats[0],
                            "logprob": stats[1],
                            "entropy": stats[2],
                            "msp": stats[3],
                            "margin": stats[4],
                        }
                    )
                text = line
                if line != decoded:
                    break
                inputs = choice.reshape(1, 1)

        def mean(key: str) -> float | None:
            return sum(row[key] for row in trace) / len(trace) if trace else None

        return Generation(
            text,
            len(tokens),
            mean("logprob"),
            mean("entropy"),
            mean("msp"),
            mean("margin"),
            tuple(trace),
        )
