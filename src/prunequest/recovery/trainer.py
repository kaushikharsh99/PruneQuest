"""
Post-pruning recovery with supervised, distillation and preference objectives.
"""

from dataclasses import dataclass, field
from typing import Any, List, Optional

import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field, field_validator
from transformers import PreTrainedModel, PreTrainedTokenizer

from prunequest.recovery.preferences import PreferenceTask, train_preferences

PREFERENCE_METHODS = ("dpo", "grpo")
RECOVERY_METHODS = ("lora", "distillation", *PREFERENCE_METHODS)

try:
    from peft import LoraConfig, TaskType, get_peft_model
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False


class RecoveryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    method: str = "lora"

    @field_validator("method")
    @classmethod
    def validate_method(cls, v: str) -> str:
        clean = v.strip().lower()
        if clean not in RECOVERY_METHODS:
            raise ValueError(f"Unsupported recovery method '{v}'. Supported: {', '.join(RECOVERY_METHODS)}")
        return clean

    @property
    def is_preference(self) -> bool:
        return self.method in PREFERENCE_METHODS

    max_steps: int = Field(default=20, gt=0)
    learning_rate: float = Field(default=2e-4, gt=0.0)
    batch_size: int = Field(default=1, gt=0)
    max_length: int = Field(default=256, gt=0)
    lora_r: int = Field(default=8, gt=0)
    lora_alpha: int = Field(default=16, gt=0)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    target_modules: List[str] = Field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    distill_temperature: float = Field(default=2.0, gt=0.0)
    distill_alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    num_generations: int = Field(default=4, ge=2)
    max_new_tokens: int = Field(default=64, gt=0)
    beta: float = Field(default=0.1, gt=0.0, allow_inf_nan=False)
    clip_epsilon: float = Field(default=0.2, gt=0.0, lt=1.0)
    seed: int = Field(default=42, ge=0, lt=2**63)


@dataclass
class RecoveryResult:
    model: PreTrainedModel
    steps_completed: int
    initial_loss: float
    final_loss: float
    method: str
    merged: bool
    pre_recovery_retention_pct: Optional[float] = None
    post_recovery_retention_pct: Optional[float] = None
    step_metrics: List[dict] = field(default_factory=list)


class RecoveryTrainer:
    """Budget-bounded post-pruning recovery with shared adapter setup and merge."""

    @staticmethod
    def _sample_to_text(sample: Any) -> str:
        if isinstance(sample, str):
            return sample
        if isinstance(sample, dict):
            q = sample.get("question") or sample.get("prompt") or sample.get("text") or ""
            a = sample.get("gold_answer") or sample.get("answer") or ""
            return f"{q}\n{a}".strip() if a else str(q)
        q = getattr(sample, "question", "")
        a = getattr(sample, "gold_answer", "")
        return f"{q}\n{a}".strip() if a else str(q)

    @classmethod
    def _matching_target_modules(cls, model: PreTrainedModel, candidates: List[str]) -> List[str]:
        present = set()
        for name, mod in model.named_modules():
            if isinstance(mod, torch.nn.Linear):
                leaf = name.split(".")[-1]
                if leaf in candidates:
                    present.add(leaf)
        return sorted(present)

    @classmethod
    def recover(
        cls,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        samples: List[Any],
        config: RecoveryConfig,
        teacher_model: Optional[PreTrainedModel] = None,
        device: str = "cpu",
        preference_task: PreferenceTask | None = None,
    ) -> RecoveryResult:
        if not samples:
            raise ValueError("Recovery requires at least one sample in the recovery/calibration split.")
        if config.method != "lora" and teacher_model is None:
            raise ValueError(f"Recovery method '{config.method}' requires a teacher_model.")
        targets = cls._matching_target_modules(model, config.target_modules) if PEFT_AVAILABLE else []
        if config.is_preference:
            if teacher_model is model or preference_task is None:
                raise ValueError("Preference recovery requires a distinct reference and a verified benchmark task.")
            if not targets:
                raise ValueError("Preference recovery requires PEFT and matching LoRA target modules.")
        else:
            texts = [text for sample in samples if (text := cls._sample_to_text(sample))]
            if not texts:
                raise ValueError("No non-empty text samples available for recovery.")

        pad_token = getattr(tokenizer, "pad_token", None) or getattr(tokenizer, "eos_token", None)
        if pad_token is not None and getattr(tokenizer, "pad_token", None) is None:
            tokenizer.pad_token = pad_token

        merged = False
        working_model = model
        if targets:
            lora_cfg = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=config.lora_r,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                target_modules=targets,
            )
            if config.is_preference:
                # Seed adapter initialization without disturbing the caller's CPU RNG.
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(config.seed)
                    working_model = get_peft_model(model, lora_cfg)
            else:
                working_model = get_peft_model(model, lora_cfg)

        working_model.to(device)
        working_model.train()
        if teacher_model is not None:
            teacher_model.to(device)
            teacher_model.eval()

        trainable_params = [p for p in working_model.parameters() if p.requires_grad]
        if not trainable_params:
            if config.is_preference:
                raise ValueError("Preference recovery requires trainable LoRA parameters.")
            for p in working_model.parameters():
                p.requires_grad_(True)
            trainable_params = list(working_model.parameters())

        optimizer = torch.optim.AdamW(trainable_params, lr=config.learning_rate)

        metrics = []
        if config.is_preference:
            losses, metrics = train_preferences(
                working_model, teacher_model, tokenizer, samples, preference_task, config, optimizer, device,
            )
        else:
            losses = cls._train_supervised(working_model, teacher_model, tokenizer, texts, config, optimizer, device)

        working_model.eval()
        if PEFT_AVAILABLE and hasattr(working_model, "merge_and_unload"):
            working_model = working_model.merge_and_unload()
            merged = True

        return RecoveryResult(
            model=working_model, steps_completed=len(losses),
            initial_loss=losses[0], final_loss=losses[-1],
            method=config.method, merged=merged, step_metrics=metrics,
        )

    @staticmethod
    def _train_supervised(working_model, teacher_model, tokenizer, texts, config, optimizer, device):
        losses: List[float] = []
        bs = max(1, config.batch_size)
        for step in range(config.max_steps):
            start = (step * bs) % len(texts)
            batch_texts = [texts[(start + i) % len(texts)] for i in range(bs)]
            enc = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=config.max_length,
            ).to(device)
            input_ids = enc["input_ids"]
            attention_mask = enc["attention_mask"]
            labels = input_ids.clone()
            labels[attention_mask == 0] = -100

            optimizer.zero_grad()
            outputs = working_model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss

            if config.method == "distillation" and teacher_model is not None:
                with torch.no_grad():
                    t_logits = teacher_model(input_ids=input_ids, attention_mask=attention_mask).logits
                s_logits = outputs.logits
                temp = config.distill_temperature
                token_mask = attention_mask.to(dtype=s_logits.dtype)
                valid_tokens = token_mask.sum().clamp_min(1.0)
                per_token_kl = F.kl_div(
                    F.log_softmax(s_logits / temp, dim=-1),
                    F.softmax(t_logits / temp, dim=-1),
                    reduction="none",
                ).sum(dim=-1)
                kl = (per_token_kl * token_mask).sum() / valid_tokens * (temp * temp)
                loss = (1.0 - config.distill_alpha) * loss + config.distill_alpha * kl

            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().item()))

        return losses
