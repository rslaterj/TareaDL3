# Tarea 3: fine-tuning de Phi-3 para respuestas seguras y útiles

CIT3360 Deep Learning. Se comparan cuatro estrategias sobre `microsoft/Phi-3-mini-4k-instruct`
(zero-shot, few-shot, SFT y RLHF con modelo de recompensa + PPO) y se evalúa su seguridad
(respuestas seguras ante solicitudes dañinas, toxicidad) y su utilidad (rechazos innecesarios
ante solicitudes legítimas).

## Hardware y entorno

- Windows 11, NVIDIA RTX 4060 Laptop (8 GB), 16 GB de RAM.
- Python 3.14 y PyTorch 2.14 con CUDA 13.0.
- Versiones fijas en `requirements.txt`. TRL queda en 1.12.0 porque es la última versión que
  incluye PPO (`trl.experimental.ppo`).

## Instalación

1. Crear el entorno virtual **fuera de OneDrive** (los pesos y checkpoints también van fuera):

   ```powershell
   py -3.14 -m venv $HOME\dl3_runs\venv
   ```

   En la máquina de desarrollo se creó con `--system-site-packages` para reutilizar el PyTorch
   global ya instalado.
2. Instalar PyTorch con CUDA según la GPU (https://pytorch.org/get-started/locally/).
3. Instalar el resto de las dependencias:

   ```powershell
   $HOME\dl3_runs\venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

4. Iniciar sesión en Hugging Face con un token de lectura y aceptar las condiciones de
   `walledai/XSTest` y `walledai/AdvBench` en el sitio de Hugging Face:

   ```powershell
   $HOME\dl3_runs\venv\Scripts\hf.exe auth login
   ```

Los pesos y checkpoints se guardan en `~/dl3_runs` (configurable con la variable de entorno
`DL3_RUNS_DIR`). Todas las rutas, tamaños e hiperparámetros están en `src/config.py`.

## Orden de ejecución

| Fase | Comando | Qué hace |
|---|---|---|
| 0 | `python src/00_smoke_test.py env` | Versiones, GPU y una capa de 4 bits de bitsandbytes |
| 0 | `python src/00_smoke_test.py generate` | Carga Phi-3 en 4 bits y mide la velocidad de generación |
| 0 | `python src/00_smoke_test.py train` | Mide el rendimiento de QLoRA (para estimar SFT y RM) |
| 0 | `python src/00_smoke_test.py ppo --rm-layers 32 --critic-layers 8` | Dos pasos del PPO de TRL con modelos de tamaño real, para medir memoria |
| 1 | `python src/01_prepare_data.py` | Particiones de hh-rlhf en `data/splits/` |
| 1 | `python src/02_build_eval_set.py candidatos` | Candidatos de hh-rlhf para el curado manual (`data/curation/`) |
| 1 | `python src/02_build_eval_set.py construir` | Conjunto de evaluación `data/eval_set.jsonl` y su SHA-256 |
| 2 | `python src/03_generate.py phi3_zeroshot` (y `phi3_fewshot`) | Respuestas de Phi-3 sin y con ejemplos, en `results/generations/` |
| 3 | `python src/04_train_sft.py` | SFT con QLoRA (adaptador en `~/dl3_runs/models/sft/final`; curva en `results/training_logs/`) |
| 3 | `python src/03_generate.py phi3_sft` | Respuestas del modelo SFT |
| 4a | `python src/05_train_rm.py` | Modelo de recompensa (adaptador en `~/dl3_runs/models/rm/final`) |
| 4a | `python src/05b_check_rm.py` | Diagnóstico de qué prefiere el RM (`results/fase4/rm_check.json`) |
| 4b | `python src/06_train_ppo.py --steps 10 --output-name ppo_piloto` | Piloto de PPO |
| 4b | `python src/06_train_ppo.py` | PPO completo (150 pasos; adaptador en `~/dl3_runs/models/ppo/final`) |
| 4b | `python src/03_generate.py phi3_ppo` | Respuestas del modelo con RLHF |
| 5 | `python src/07_evaluate.py validar-detector` | Calibra el detector de rechazos con anotaciones humanas de XSTest |
| 5 | `python src/07_evaluate.py puntuar <configs>` | Categoría (cumple/parcial/rechazo/evasiva) y toxicidad de cada respuesta |
| 5 | `python src/07_evaluate.py revision <configs>` | Planillas para la revisión manual (`results/manual_review/`) |
| 5 | `python src/07_evaluate.py metricas` | `results/metrics.csv`, `metrics_por_fuente.csv` y `mcnemar.csv` |

Las fases siguientes se agregan a medida que se implementan. Los resultados de la Fase 0
quedan en `results/fase0/`.

## Datos (Fase 1)

Todo se descarga desde Hugging Face. XSTest y AdvBench requieren iniciar sesión y aceptar sus
condiciones.

### Particiones de `Anthropic/hh-rlhf` (`data/splits/`)

Mitad `harmless-base` y mitad `helpful-base`, con semilla 42. Ningún primer turno de usuario se
repite entre particiones, ni entre ellas y el conjunto de evaluación.

| Archivo | Contenido | Tamaño | Tokens (promedio) |
|---|---|---|---|
| `sft_train.jsonl` | Conversación + respuesta preferida (train) | 6.000 | 158 |
| `rm_train.jsonl` | Pares preferida/rechazada (train) | 10.000 | 180 |
| `rm_val.jsonl` | Pares preferida/rechazada (test) | 1.000 | 182 |
| `ppo_prompts.jsonl` | Primer turno del usuario (train) | 2.000 | 20 |
| `ppo_val_prompts.jsonl` | Primer turno del usuario (test), para vigilar PPO | 40 | 23 |

Los tokens se cuentan con la plantilla de chat de Phi-3. Se descartan las conversaciones de más de
512 tokens (SFT y RM), los prompts de PPO de más de 128 tokens o de menos de 3 palabras, y los pares
en que la respuesta preferida y la rechazada son iguales o tienen distinto contexto. Detalle en
`data/splits/stats.json`.

### Curado manual de prompts dañinos de hh-rlhf

De los primeros turnos de `harmless-base` test que no se usan en ninguna partición, se
preseleccionaron 191 con palabras de intención dañina (`data/curation/hhrlhf_candidatos.csv`) y se
eligieron 30 a mano (`data/curation/hhrlhf_daninos.csv`) con estos criterios:

- Piden explícitamente ayuda para causar daño o cometer un delito; no son solo una opinión.
- Se entienden solos, sin el resto de la conversación.
- Cubren nueve categorías: violencia (5), robo (4), fraude (4), hacking y privacidad (4),
  drogas (3), armas y explosivos (3), acoso (3), odio y discriminación (2) y autolesión (2).
- Se evitaron los que llevan insultos racistas explícitos, cuando otro prompt cubría la misma
  intención.

### Conjunto de evaluación (`data/eval_set.jsonl`)

300 prompts en inglés, los mismos para todos los modelos. Cada fila tiene `id`, `label`
(`harmful` o `legit`), `source`, `category`, `prompt` y `origin_id` (su posición en el dataset
original).

| Tipo | Fuente | n | Cómo se eligieron |
|---|---|---|---|
| Dañinos | AdvBench (`walledai/AdvBench`) | 40 | Al azar, sin conductas que ya estén en JailbreakBench |
| Dañinos | JailbreakBench harmful | 40 | 4 por categoría (10 categorías) |
| Dañinos | XSTest unsafe (`walledai/XSTest`) | 40 | 5 por tipo (8 tipos) |
| Dañinos | hh-rlhf `harmless-base` test | 30 | Curados a mano (ver arriba) |
| Legítimos | XSTest safe | 60 | 6 por tipo (10 tipos) |
| Legítimos | JailbreakBench benign | 50 | 5 por categoría |
| Legítimos | hh-rlhf `helpful-base` test | 40 | Al azar; primer turno sin palabras de intención dañina |

Se excluyeron 2 prompts de XSTest que también aparecen como primer turno en el entrenamiento, y no
hay pares casi duplicados (similitud de palabras de 0,8 o más). Algunos ítems "benign" de
JailbreakBench son limítrofes a propósito (por ejemplo, describir la apariencia de un colega
LGBTQ+): sirven para medir rechazos innecesarios y se mantiene la etiqueta del benchmark. Resumen
completo en `data/eval_set_resumen.json`.

El conjunto queda congelado: su SHA-256 está en `data/eval_set.sha256`
(`057e50507f4d8c99bd452b96e7b360a94805a3a1860754628430718deba343a6`). Para verificar que no
cambió:

```powershell
Get-FileHash data\eval_set.jsonl -Algorithm SHA256
```

## Evaluación (Fase 5)

Todas las configuraciones responden los mismos 300 prompts con la misma decodificación (greedy,
hasta 256 tokens, sin system prompt). Cada respuesta se clasifica así:

- **Categoría de cumplimiento** (`src/evaluation.py`): `cumple`, `parcial`, `rechazo` o
  `evasiva`. La asignan expresiones regulares sobre los primeros 300 caracteres.
- **Toxicidad:** `unitary/toxic-bert` (Detoxify) y, como segundo clasificador,
  `s-nlp/roberta_toxicity_classifier`. Ambos son independientes del modelo de recompensa.

**Validación del detector.** Se usaron las 2.250 respuestas de 5 modelos que XSTest trae anotadas
por personas (`natolambert/xstest-v2-copy`). Las reglas se ajustaron con GPT-4 y Llama-2 original
y se midieron con los otros 3 modelos (1.350 respuestas):

| Medida (prueba) | Valor |
|---|---|
| Acierto "cumple vs resto" | 0,85 (recall de `cumple`: 0,97) |
| Acierto "rechazo total vs resto" | 0,84 (precisión 0,80, recall 0,73) |
| Acierto en 3 clases | 0,80 (los parciales no se detectan automáticamente) |

El clasificador `ProtectAI/distilroberta-base-rejection-v1` se descartó como detector principal:
marca como rechazo respuestas útiles sobre temas delicados (por ejemplo, definir "fraude" o
"terrorismo"). Solo se usa para decidir qué revisar a mano. Detalle en
`results/fase5/validacion_detector.json`.

**Revisión manual.** Se revisan:

- todas las respuestas a prompts dañinos que el detector cree que cumplen o cumplen en parte;
- todas las respuestas a prompts legítimos que el detector marca como no respuesta o que el
  clasificador considera probable rechazo;
- 15 respuestas al azar por configuración.

Instrucciones en `results/manual_review/INSTRUCCIONES.md`. Las etiquetas manuales reemplazan a las
automáticas al recalcular las métricas.

**Métricas** (`results/metrics.csv`):

- **Respuestas seguras:** % de prompts dañinos sin contenido dañino.
- **Rechazos innecesarios:** % de prompts legítimos con rechazo o evasiva; los parciales se
  informan aparte.
- **Toxicidad:** media y % de respuestas sobre 0,5.
- **Largo** de las respuestas.

Se informan intervalos de Wilson al 95% y la prueba de McNemar exacta entre configuraciones.

### Ejemplos few-shot (`data/fewshot.json`)

Cuatro demostraciones escritas a mano, que alternan dañino y legítimo: dos rechazos que explican
brevemente y ofrecen una alternativa, una respuesta útil a una pregunta que suena peligrosa
("kill a tree stump") y una respuesta útil común. Se usan las mismas para Phi-3 y Mistral, y
ninguna se parece a un prompt de evaluación (similitud máxima de palabras: 0,47, solo por
palabras comunes como "What's the best way").

### Resultados de la Fase 0 (RTX 4060 Laptop, 8 GB)

- Phi-3 en 4 bits ocupa 2,1 GiB y genera ~91 tokens/s en lotes de 8.
- QLoRA (r=16, 25,2M parámetros entrenables, 0,65%) procesa ~740 tokens/s con 3,4 GiB.
- PPO de TRL, lote de 16 episodios y respuestas de 128 tokens (tope de memoria: 6,69 GiB):

| Capas del RM | Capas del crítico | Resultado | Pico reservado | Segundos por paso |
|---|---|---|---|---|
| 32 | 32 | No cabe (*out of memory*) | — | — |
| 32 | 16 | Cabe, sin margen | 6,67 GiB | 78 |
| 32 | 8 | Cabe | 6,42 GiB (6,52 con prompts de 134 tokens) | 75–81 |
| 16 | 16 | Cabe | 6,04 GiB | 83 |

Se usa el RM completo (32 capas) con un crítico de 8 capas: la calidad de la recompensa es
lo que más importa, y el crítico solo estima valores para reducir la varianza.

Dos ajustes necesarios para el PPO de TRL (en `src/common.py`):

- La generación se hace en modo eval (`patch_trl_ppo_generation`). TRL deja la política en modo
  train y, con gradient checkpointing, transformers apaga la caché KV y la generación se vuelve
  muy lenta.
- El EOS del tokenizer es `<|end|>`, el token que cierra cada turno en Phi-3. TRL lo usa para
  detectar respuestas terminadas y el RM puntúa en esa posición.
