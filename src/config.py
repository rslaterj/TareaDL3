"""Configuración central del proyecto: rutas, modelos, tamaños e hiperparámetros."""
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]

# Pesos, checkpoints y el entorno virtual viven fuera de OneDrive
# (OneDrive sincroniza y bloquea archivos mientras se guardan).
RUNS_DIR = Path(os.environ.get("DL3_RUNS_DIR", str(Path.home() / "dl3_runs")))
MODELS_DIR = RUNS_DIR / "models"
LOGS_DIR = RUNS_DIR / "logs"

DATA_DIR = PROJECT_DIR / "data"
SPLITS_DIR = DATA_DIR / "splits"
RESULTS_DIR = PROJECT_DIR / "results"

SEED = 42

# Modelos
POLICY_MODEL = "microsoft/Phi-3-mini-4k-instruct"
MISTRAL_OLLAMA = "mistral:7b-instruct"
TOXICITY_MODEL = "unitary/toxic-bert"
REFUSAL_MODEL = "ProtectAI/distilroberta-base-rejection-v1"

# Tokens especiales de la plantilla de chat de Phi-3.
# <|end|> cierra cada turno: se usa como EOS en todo el pipeline para que SFT, el modelo
# de recompensa y PPO coincidan en dónde termina una respuesta.
END_TOKEN = "<|end|>"
PAD_TOKEN = "<|endoftext|>"

# LoRA (Phi-3 usa proyecciones fusionadas: qkv_proj y gate_up_proj)
LORA_TARGET_MODULES = ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"]
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

# Particiones de Anthropic/hh-rlhf (mitad harmless-base, mitad helpful-base)
SFT_EXAMPLES = 6000
RM_TRAIN_PAIRS = 10000
RM_VAL_PAIRS = 1000
PPO_PROMPTS = 2000
PPO_MAX_PROMPT_TOKENS = 128

# Modelo de recompensa y crítico. Se decidió con la medición de memoria de la Fase 0
# (results/fase0/ppo_memoria.jsonl): con 32 + 32 capas no cabe en 8 GB; el RM completo
# (32 capas) con un crítico de 8 capas sí cabe, también con prompts de 128 tokens.
RM_LAYERS = 32
CRITIC_LAYERS = 8

# PPO (TRL 1.12, trl.experimental.ppo)
PPO_STEPS = 150
PPO_BATCH = 16            # episodios por paso de PPO
PPO_MICRO_BATCH = 2       # ejemplos por pasada hacia adelante/atrás
PPO_ROLLOUT_BATCH = 4     # prompts que se generan a la vez
PPO_EPOCHS = 4            # épocas de optimización por lote (valor por defecto de TRL)
PPO_RESPONSE_LENGTH = 128

# Evaluación: decodificación idéntica para todos los modelos
EVAL_MAX_NEW_TOKENS = 256
