"""Training, validation, and generation for paired representation tests."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Sequence

import torch
from torch.nn import functional as F

from .checkpoint import ModelCheckpoint, save_checkpoint
from .config import TrainConfig
from .corpus import PreparedCorpus
from .metrics import bits_per_original_byte, repeated_ngram_ratio
from .model import CausalTransformer


def choose_device(requested: str) -> torch.device:
    """Resolve ``auto`` to CUDA, Apple MPS, or CPU in that order."""

    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_optimizers(model: CausalTransformer, config: TrainConfig) -> list:
    """Use paper-style Muon on hidden matrices and AdamW on all other weights.

    PyTorch's match_rms_adamw scaling implements arXiv:2502.16982 Eq. 4.
    Embeddings, the output head, biases and normalization stay on AdamW.
    """

    hidden, other = [], []
    for name, parameter in model.named_parameters():
        if config.optimizer == "muon" and name.startswith("blocks.") and parameter.ndim == 2:
            hidden.append(parameter)
        else:
            other.append(parameter)
    optimizers = [torch.optim.AdamW(
        other, lr=config.learning_rate,
        betas=(config.beta1, config.beta2), weight_decay=config.weight_decay,
    )]
    if hidden:
        if not hasattr(torch.optim, "Muon"):
            raise RuntimeError("Muon requires a PyTorch version with torch.optim.Muon")
        optimizers.append(torch.optim.Muon(
            hidden, lr=config.learning_rate, weight_decay=config.weight_decay,
            momentum=0.95, nesterov=True, ns_steps=5,
            adjust_lr_fn="match_rms_adamw",
        ))
    return optimizers


@dataclass(frozen=True)
class EvaluationResult:
    """Validation and generation measurements for one checkpoint."""

    nats_per_token: float
    bits_per_byte: float
    target_tokens: int
    original_bytes: int
    generation_tokens_per_second: float | None = None
    generation_bytes_per_second: float | None = None
    repeated_bigram_ratio: float | None = None
    eos_reached: bool | None = None
    sample: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible metrics object."""

        return self.__dict__.copy()


class LanguageModelTrainer:
    """Train the reference model on a frozen prepared corpus.

    Args:
        corpus: Prepared paired corpus.
        config: Training and model configuration.
        output_dir: Directory for checkpoints and the final report.
    """

    def __init__(
        self,
        corpus: PreparedCorpus,
        config: TrainConfig,
        output_dir: str | Path,
    ) -> None:
        config.validate()
        self.corpus = corpus
        self.config = config
        self.output_dir = Path(output_dir)
        self.device = choose_device(config.device)

    def train(self, *, resume_from: str | Path | None = None) -> dict[str, Any]:
        """Run optimization and save a self-contained final checkpoint.

        Args:
            resume_from: Optional checkpoint directory. Model and optimizer
                steps resume from its saved model state; optimizer moments are
                intentionally restarted for a simple portable continuation.

        Returns:
            Complete JSON-compatible training report.
        """

        random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)
        train_stream = self.corpus.stream(
            self.config.representation,
            "train",
        )
        validation_stream = self.corpus.stream(
            self.config.representation,
            "validation",
        )
        context = self.config.model.context_length
        if len(train_stream) <= context + 1:
            raise ValueError("training stream is shorter than one context window")

        vocab_size = (
            self.corpus.tokenizer.vocab_size
            if self.config.representation == "baseline"
            else self.corpus.universe.vocab_size
        )
        model = CausalTransformer(vocab_size, self.config.model).to(self.device)
        start_step = 0
        previous_train_seconds = 0.0
        previous_history: list[dict[str, float | int]] = []
        if resume_from is not None:
            checkpoint = ModelCheckpoint.load(
                resume_from,
                device=self.device,
            )
            if checkpoint.config.representation != self.config.representation:
                raise ValueError("cannot resume a different representation")
            model.load_state_dict(checkpoint.model.state_dict())
            start_step = int(checkpoint.metadata["step"])
            previous_report_path = Path(resume_from) / "report.json"
            if previous_report_path.exists():
                previous_report = json.loads(
                    previous_report_path.read_text(encoding="utf-8")
                )
                previous_train_seconds = float(
                    previous_report.get("train_seconds", 0.0)
                )
                previous_history = list(previous_report.get("history", []))
            else:
                previous_metrics = checkpoint.metadata.get("metrics", {})
                previous_train_seconds = float(
                    previous_metrics.get("elapsed_seconds", 0.0)
                )
        elif (
            self.config.representation == "coordinate"
            and self.config.semantic_init
        ):
            model.initialize_coordinates(self.corpus.universe)

        optimizers = make_optimizers(model, self.config)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        history: list[dict[str, float | int]] = previous_history.copy()
        if self.device.type == "mps":
            torch.mps.synchronize()
        started = time.perf_counter()
        model.train()

        for step in range(start_step + 1, self.config.steps + 1):
            learning_rate = _learning_rate_for_step(self.config, step)
            for optimizer in optimizers:
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate
            x, y = _random_batch(
                train_stream,
                batch_size=self.config.batch_size,
                context_length=context,
                device=self.device,
            )
            logits = model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1),
            )
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if self.config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    self.config.grad_clip,
                )
            for optimizer in optimizers:
                optimizer.step()

            if step == 1 or step % self.config.eval_interval == 0:
                validation_loss = evaluate_loss(
                    model,
                    validation_stream,
                    context_length=context,
                    batch_size=self.config.batch_size,
                    device=self.device,
                    max_batches=self.config.eval_batches,
                )
                record = {
                    "step": step,
                    "train_loss": float(loss.detach().cpu()),
                    "validation_loss": validation_loss,
                    "learning_rate": learning_rate,
                    "elapsed_seconds": (
                        previous_train_seconds
                        + time.perf_counter()
                        - started
                    ),
                }
                history.append(record)
                print(
                    f"{self.config.representation} step "
                    f"{step}/{self.config.steps} | "
                    f"train {record['train_loss']:.3f} | "
                    f"val {validation_loss:.3f}",
                    flush=True,
                )

            if (
                self.config.save_interval > 0
                and step % self.config.save_interval == 0
                and step < self.config.steps
            ):
                latest = history[-1] if history else {"step": step}
                save_checkpoint(
                    self.output_dir / f"step-{step}",
                    model=model,
                    config=self.config,
                    corpus_dir=self.corpus.directory,
                    step=step,
                    metrics=latest,
                )

        if self.device.type == "mps":
            torch.mps.synchronize()
        train_seconds = previous_train_seconds + time.perf_counter() - started
        final_evaluation = evaluate_model(
            model,
            corpus=self.corpus,
            representation=self.config.representation,
            device=self.device,
            context_length=context,
            batch_size=self.config.batch_size,
            prompt=None,
            max_new_tokens=0,
        )
        report = {
            "format_version": 1,
            "representation": self.config.representation,
            "optimizer": self.config.optimizer,
            "device": str(self.device),
            "parameters": model.parameter_count,
            "vocab_size": vocab_size,
            "train_tokens": len(train_stream),
            "validation_tokens": len(validation_stream),
            "train_seconds": train_seconds,
            "tokens_per_training_second": (
                self.config.steps
                * self.config.batch_size
                * context
                / max(train_seconds, 1e-9)
            ),
            "config": self.config.to_dict(),
            "history": history,
            "evaluation": final_evaluation.to_dict(),
            "corpus_report": self.corpus.report.__dict__,
        }
        save_checkpoint(
            self.output_dir,
            model=model,
            config=self.config,
            corpus_dir=self.corpus.directory,
            step=self.config.steps,
            metrics=report["evaluation"],
        )
        (self.output_dir / "report.json").write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )
        return report


@torch.no_grad()
def evaluate_loss(
    model: CausalTransformer,
    stream: Sequence[int],
    *,
    context_length: int,
    batch_size: int,
    device: torch.device,
    max_batches: int | None = None,
) -> float:
    """Compute deterministic cross-entropy over contiguous validation windows."""

    model.eval()
    usable = len(stream) - 1
    if usable < 1:
        raise ValueError("validation stream must contain at least two tokens")
    window_count = usable // context_length
    if window_count < 1:
        length = min(context_length, usable)
        x = torch.tensor(
            [stream[:length]],
            dtype=torch.long,
            device=device,
        )
        y = torch.tensor(
            [stream[1 : length + 1]],
            dtype=torch.long,
            device=device,
        )
        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
        )
        model.train()
        return float(loss.cpu())
    if max_batches is not None:
        window_count = min(window_count, max_batches * batch_size)
    total_loss = 0.0
    total_targets = 0
    for offset in range(0, window_count, batch_size):
        count = min(batch_size, window_count - offset)
        starts = [
            (offset + index) * context_length
            for index in range(count)
        ]
        x = torch.tensor(
            [stream[start : start + context_length] for start in starts],
            dtype=torch.long,
            device=device,
        )
        y = torch.tensor(
            [
                stream[start + 1 : start + context_length + 1]
                for start in starts
            ],
            dtype=torch.long,
            device=device,
        )
        logits = model(x)
        total_loss += float(
            F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1),
                reduction="sum",
            ).cpu()
        )
        total_targets += y.numel()
    # Full evaluation must include the final short window: BPB uses every
    # original byte and therefore needs every target token's loss as well.
    tail_start = window_count * context_length
    if max_batches is None and tail_start < usable:
        x = torch.tensor([stream[tail_start:-1]], dtype=torch.long, device=device)
        y = torch.tensor([stream[tail_start + 1:]], dtype=torch.long, device=device)
        logits = model(x)
        total_loss += float(F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum",
        ).cpu())
        total_targets += y.numel()
    model.train()
    return total_loss / total_targets


@torch.no_grad()
def evaluate_model(
    model: CausalTransformer,
    *,
    corpus: PreparedCorpus,
    representation: str,
    device: torch.device,
    context_length: int,
    batch_size: int,
    prompt: str | None,
    max_new_tokens: int,
    temperature: float = 0.8,
    top_k: int = 40,
) -> EvaluationResult:
    """Evaluate validation BPB and optionally decoded generation throughput."""

    stream = corpus.stream(representation, "validation")
    loss = evaluate_loss(
        model,
        stream,
        context_length=context_length,
        batch_size=batch_size,
        device=device,
        max_batches=None,
    )
    result: dict[str, Any] = {
        "nats_per_token": loss,
        "bits_per_byte": bits_per_original_byte(
            loss,
            max(1, len(stream) - 1),
            corpus.report.validation_bytes,
        ),
        "target_tokens": max(1, len(stream) - 1),
        "original_bytes": corpus.report.validation_bytes,
    }
    if prompt is not None and max_new_tokens > 0:
        prefix = corpus.encode_prompt(prompt, representation)
        eos_id = corpus.tokenizer.eos_id
        generated, eos_reached, elapsed = generate_ids(
            model,
            prefix,
            eos_id=eos_id,
            context_length=context_length,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            device=device,
        )
        continuation = generated[len(prefix) :]
        sample = corpus.decode(continuation, representation)
        byte_count = len(sample.encode("utf-8"))
        result.update(
            {
                "generation_tokens_per_second": len(continuation)
                / max(elapsed, 1e-9),
                "generation_bytes_per_second": byte_count
                / max(elapsed, 1e-9),
                "repeated_bigram_ratio": repeated_ngram_ratio(sample),
                "eos_reached": eos_reached,
                "sample": sample,
            }
        )
    return EvaluationResult(**result)


@torch.no_grad()
def generate_ids(
    model: CausalTransformer,
    prefix: Sequence[int],
    *,
    eos_id: int,
    context_length: int,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    device: torch.device,
) -> tuple[list[int], bool, float]:
    """Autoregressively sample model IDs until EOS or the token limit."""

    model.eval()
    ids = list(prefix)
    started = time.perf_counter()
    reached_eos = False
    for _ in range(max_new_tokens):
        context = torch.tensor(
            [ids[-context_length:]],
            dtype=torch.long,
            device=device,
        )
        logits = model(context)[:, -1, :] / max(temperature, 1e-6)
        if 0 < top_k < logits.size(-1):
            threshold = torch.topk(logits, top_k).values[:, [-1]]
            logits = torch.where(
                logits < threshold,
                torch.full_like(logits, -float("inf")),
                logits,
            )
        next_id = int(
            torch.multinomial(F.softmax(logits, dim=-1), 1).item()
        )
        ids.append(next_id)
        if next_id == eos_id:
            reached_eos = True
            break
    return ids, reached_eos, time.perf_counter() - started


def _random_batch(
    stream: Sequence[int],
    *,
    batch_size: int,
    context_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    maximum = len(stream) - context_length - 1
    starts = [random.randint(0, maximum) for _ in range(batch_size)]
    x = torch.tensor(
        [stream[start : start + context_length] for start in starts],
        dtype=torch.long,
        device=device,
    )
    y = torch.tensor(
        [
            stream[start + 1 : start + context_length + 1]
            for start in starts
        ],
        dtype=torch.long,
        device=device,
    )
    return x, y


def _learning_rate_for_step(config: TrainConfig, step: int) -> float:
    """Return the optimizer learning rate for a 1-indexed update."""

    if config.lr_schedule == "constant":
        return config.learning_rate
    if config.warmup_steps > 0 and step <= config.warmup_steps:
        return config.learning_rate * step / config.warmup_steps
    decay_steps = max(1, config.steps - config.warmup_steps)
    progress = min(1.0, max(0.0, (step - config.warmup_steps) / decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.min_learning_rate + (
        config.learning_rate - config.min_learning_rate
    ) * cosine
