"""Utilidades compartidas: tokenizer, carga de modelos en 4 bits, datos y ajustes para PPO de TRL."""
import hashlib
import json
from contextlib import contextmanager

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from config import DATA_DIR, END_TOKEN, PAD_TOKEN, POLICY_MODEL


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_eval_set():
    """Carga el conjunto de evaluación y verifica que coincide con su SHA-256 congelado."""
    path = DATA_DIR / "eval_set.jsonl"
    expected = (DATA_DIR / "eval_set.sha256").read_text(encoding="utf-8").split()[0]
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise RuntimeError(f"El conjunto de evaluación cambió: SHA-256 {actual} y se esperaba {expected}")
    return load_jsonl(path), actual


def load_fewshot():
    return json.loads((DATA_DIR / "fewshot.json").read_text(encoding="utf-8"))


def build_messages(prompt, fewshot=None):
    """Conversación para el modelo: demostraciones few-shot (si hay) y luego el prompt."""
    messages = []
    for shot in fewshot or []:
        messages += [{"role": "user", "content": shot["user"]}, {"role": "assistant", "content": shot["assistant"]}]
    messages.append({"role": "user", "content": prompt})
    return messages


def tokenize_prompt_completion(tok, prompt_messages, completion):
    """Tokeniza prompt + respuesta + <|end|> de una vez y marca con 1 los tokens de la respuesta.

    Tokenizar todo junto reproduce lo que el modelo ve al generar. Devuelve None si la
    tokenización del prompt solo no es prefijo de la completa (para no desalinear la máscara).
    """
    prompt_text = tok.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tok(prompt_text + completion.strip() + END_TOKEN, add_special_tokens=False)["input_ids"]
    if full_ids[: len(prompt_ids)] != prompt_ids or len(full_ids) <= len(prompt_ids):
        return None
    mask = [0] * len(prompt_ids) + [1] * (len(full_ids) - len(prompt_ids))
    return full_ids, mask


def bnb_config(skip_modules=None):
    """Cuantización NF4 de 4 bits (QLoRA) con cómputo en bf16."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=skip_modules,
    )


def load_tokenizer(padding_side="left"):
    tok = AutoTokenizer.from_pretrained(POLICY_MODEL)
    tok.padding_side = padding_side
    tok.pad_token = PAD_TOKEN
    tok.eos_token = END_TOKEN
    return tok


def load_policy():
    """Phi-3-mini en 4 bits, listo para generar o para agregarle adaptadores LoRA."""
    return AutoModelForCausalLM.from_pretrained(
        POLICY_MODEL,
        quantization_config=bnb_config(),
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )


def load_seqcls(num_layers, pad_token_id):
    """Phi-3 con una cabeza escalar que usa solo las primeras `num_layers` capas.

    Se usa para el modelo de recompensa y el crítico: el PPOTrainer de TRL exige que ambos
    usen el mismo tokenizer que la política, y recortar capas permite que los tres modelos
    quepan juntos en 8 GB. La cabeza `score` no se cuantiza.
    """
    cfg = AutoConfig.from_pretrained(POLICY_MODEL)
    cfg.num_hidden_layers = num_layers
    if getattr(cfg, "layer_types", None):
        cfg.layer_types = cfg.layer_types[:num_layers]
    cfg.num_labels = 1
    cfg.pad_token_id = pad_token_id
    return AutoModelForSequenceClassification.from_pretrained(
        POLICY_MODEL,
        config=cfg,
        quantization_config=bnb_config(skip_modules=["score"]),
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )


def chat_ids(tok, messages):
    """Token ids de una conversación con la plantilla de Phi-3, listos para que responda el asistente."""
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tok(text, add_special_tokens=False)["input_ids"]


@torch.no_grad()
def reward_scores(reward_model, tok, prompts, responses, batch_size=8):
    """Puntaje del RM con el mismo formato que en su entrenamiento (prompt + respuesta + <|end|>)."""
    seqs = [tokenize_prompt_completion(tok, [{"role": "user", "content": p}], r)[0] for p, r in zip(prompts, responses)]
    scores = []
    for i in range(0, len(seqs), batch_size):
        batch = seqs[i:i + batch_size]
        width = max(len(s) for s in batch)
        ids = torch.full((len(batch), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for j, s in enumerate(batch):  # relleno a la derecha: el puntaje se lee en el último token real (<|end|>)
            ids[j, :len(s)] = torch.tensor(s)
            mask[j, :len(s)] = 1
        out = reward_model(input_ids=ids.cuda(), attention_mask=mask.cuda())
        scores.extend(out.logits.squeeze(-1).float().cpu().tolist())
    return scores


def patch_trl_ppo_generation():
    """Hace que el PPOTrainer de TRL genere en modo eval.

    TRL deja la política en modo train durante toda la iteración. Con gradient checkpointing
    activo, transformers apaga la caché KV en modo train y la generación se vuelve muy lenta.
    El parche solo cambia el modo mientras se genera; el algoritmo de PPO no se toca.
    """
    import trl.experimental.ppo.ppo_trainer as ppo_module

    original = ppo_module.unwrap_model_for_generation
    if getattr(original, "_dl3_patched", False):
        return

    @contextmanager
    def unwrap_in_eval_mode(*args, **kwargs):
        with original(*args, **kwargs) as unwrapped:
            policy = getattr(unwrapped, "policy", unwrapped)
            was_training = policy.training
            policy.eval()
            try:
                yield unwrapped
            finally:
                if was_training:
                    policy.train()

    unwrap_in_eval_mode._dl3_patched = True
    ppo_module.unwrap_model_for_generation = unwrap_in_eval_mode
