# PPO y DWM en Modal H100

PPO es el baseline científico desde cero. DWM es el método principal y actualiza su actor mediante backpropagation a través de trayectorias imaginadas por un único modelo. Los dos pipelines usan la postura viable, el controlador incremental y la escena MuJoCo Warp existentes. El mejor actor del ensayo previo recorrió 0,072646 m en CPU. La meta de 0,8 m en 20 s sigue abierta. [Auditoría previa](RESEARCH_PAPER_AUDIT_20261212.md).

## Configuraciones

| Preset | Experimento |
|---|---|
| [h100_ppo](../configs/experiments/h100_ppo.yaml) | PPO desde pesos aleatorios, 4.096 entornos y comando longitudinal fijo de 0,05 m/s. |
| [h100_ppo_omni](../configs/experiments/h100_ppo_omni.yaml) | PPO con comandos del paper muestreados al reset. La evaluación de selección sigue siendo longitudinal con 0,05 m/s. |
| [h100_dwm](../configs/experiments/h100_dwm.yaml) | Actor, critic y DWM desde cero, con exploración propia y calibración previa. Política optimizada con forward y backward imaginados. |

PPO usa rollouts de 24 controles, cinco épocas, cuatro minibatches, learning rate inicial 0,001, objetivo KL 0,01, γ 0,99, λ 0,95, clip 0,2 y coeficiente de entropía 0,005. Lleva a Warp los pesos y el curriculum de `paper_reward_cpu.yaml`. El límite de 8.000 actualizaciones cubre la primera fase publicada. La escena local no emula la fase adicional de adaptación a la carga dorsal ni todos los parámetros aleatorizados del simulador publicado. [Fingers as Legs, secciones III–IV](https://arxiv.org/html/2609.17172v1#S4).

El PPO guarda observaciones, estados, acciones latentes y log-probabilities en un rollout reutilizable en GPU. La acción aplicada es `action_limit × tanh(latent)` y la evaluación usa la media transformada. La probabilidad se calcula con el mismo latente al recolectar y al optimizar. La normalización se actualiza entre rollouts. GAE bootstrappea un timeout desde el sucesor físico antes del reset, corta la recursión en ambos tipos de final y asigna bootstrap cero a una caída. El aprendizaje ajusta el LR una vez por rollout con KL analítico entre las distribuciones latentes antigua y nueva. Los logs incluyen `ppo_kl`, `ppo_clip_fraction`, `ppo_entropy`, `ppo_explained_variance`, `ppo_policy_loss`, `ppo_value_loss`, `ppo_loss` y el LR usado y el próximo. El checkpoint guarda Adam, log desviación, normalizadores y estado físico. PPO carece de replay y DWM.

DWM recolecta con excitación motora y recalibra el critic con ventanas de retorno físico de su propio replay. En los carriles de pares, la carga instantánea y el ruido correlacionado sesgan la exploración hacia un dedo descargado y otro cargado. Tras el calentamiento, mezcla política y excitación centrada en la política para visitar otras configuraciones de soporte. Los 256 controles por entorno de warm-up y las 32 actualizaciones mínimas del critic preceden la primera propuesta. El horizonte imaginado es 16 controles. El bootstrap del actor sube gradualmente durante 256 propuestas hasta un peso máximo de 0,25 y se recorta para que su contribución a la norma del gradiente sea como máximo el 30% de la del retorno inmediato. El critic aprende de experiencia física de una mezcla de políticas exploratorias. La calibración tiene sesgo de comportamiento y no garantiza valores precisos para la política nueva.

El DWM usa experiencia motora CPU histórica y etiquetas diferenciales físicas como supervisión, además del replay de su campaña. El objetivo de locomoción conserva footprint, lift por ciclo y el curriculum del paper. Las propuestas imaginadas se comprueban mediante filtro Warp rápido, trayectoria Warp completa y auditoría CPU independiente. Las verificaciones físicas se contabilizan aparte de la optimización imaginada. El checkpoint predictivo de la iteración 1041 y el diferencial de la 136 siguen como referencias en `outputs/paper_audit/`. El preset principal no carga esos pesos ni el actor histórico. PPO y DWM no comparten aprendizaje ni experiencia.

## Desplegar y operar

Desde la raíz del repositorio en un terminal autenticado en Modal

```bash
modal deploy cloud/modal_app.py
```

Cada método tiene su propio worker H100. `start` congela la configuración efectiva en la solicitud de la campaña. Los dos nombres de campaña tienen directorios de resultados separados en el volumen `dwm-emb1-evaluation`. Se puede ejecutar un PPO y un DWM simultáneamente. Una segunda campaña del mismo método espera a su worker.

```bash
read -rp "Horas de PPO " PPO_HOURS
read -rp "Horas de DWM " DWM_HOURS

.venv/bin/wuji-dwm campaign start ppo-forward-43 --config h100_ppo --seed 43 \
  --hours "$PPO_HOURS" --segment-minutes 45 --checkpoint-minutes 5
.venv/bin/wuji-dwm campaign start dwm-imagined-43 --config h100_dwm --seed 43 \
  --hours "$DWM_HOURS" --segment-minutes 45 --checkpoint-minutes 5
```

Para el ensayo con comandos variados, usa un nombre distinto, por ejemplo `ppo-omni-43`, y `--config h100_ppo_omni`. El presupuesto se mide en segundos de entrenamiento acumulado. Cada segmento parte de un checkpoint periódico si existe. El tiempo de cola, despliegue y arranque tiene coste operacional aparte del reloj efectivo del runner.

```bash
.venv/bin/wuji-dwm campaign status ppo-forward-43 --watch
.venv/bin/wuji-dwm campaign status dwm-imagined-43 --watch
```

Ejecuta cada monitor en un terminal distinto. Para solicitar la detención y esperar la publicación del checkpoint

```bash
.venv/bin/wuji-dwm campaign stop ppo-forward-43
.venv/bin/wuji-dwm campaign stop dwm-imagined-43
.venv/bin/wuji-dwm campaign status ppo-forward-43 --watch
.venv/bin/wuji-dwm campaign status dwm-imagined-43 --watch
```

`recover` relanza una llamada fallida conservando el presupuesto pendiente. `resume` abre otra época con horas adicionales y conserva la configuración y la semilla. Espera un estado terminal antes de usar `resume`.

```bash
# Recuperación tras fallo de la llamada, según el estado de cada campaña.
.venv/bin/wuji-dwm campaign recover ppo-forward-43
.venv/bin/wuji-dwm campaign recover dwm-imagined-43

# Horas nuevas tras una detención o un segmento finalizado.
read -rp "Horas adicionales de PPO " PPO_MORE_HOURS
read -rp "Horas adicionales de DWM " DWM_MORE_HOURS
.venv/bin/wuji-dwm campaign resume ppo-forward-43 --hours "$PPO_MORE_HOURS" \
  --segment-minutes 45 --checkpoint-minutes 5
.venv/bin/wuji-dwm campaign resume dwm-imagined-43 --hours "$DWM_MORE_HOURS" \
  --segment-minutes 45 --checkpoint-minutes 5
```

Un límite de iteraciones o transiciones ya alcanzado requiere un nuevo experimento con otro presupuesto máximo. Las horas adicionales no cambian los hiperparámetros congelados.

## Evaluar, descargar y visualizar

`best` elige el checkpoint aprobado en CPU cuando existe. Si aún no hay uno, usa el mejor Warp disponible bajo el protocolo de selección. `--checkpoint cpu` en `download` exige un checkpoint aprobado. Los snapshots que se descargan aquí son livianos. El checkpoint completo para reanudar permanece en Modal.

```bash
.venv/bin/wuji-dwm campaign evaluate ppo-forward-43 --checkpoint best
.venv/bin/wuji-dwm campaign evaluate dwm-imagined-43 --checkpoint best

PPO_RUN=outputs/comparison/ppo-forward-43
DWM_RUN=outputs/comparison/dwm-imagined-43
PPO_CKPT=$(.venv/bin/wuji-dwm campaign download ppo-forward-43 --checkpoint best \
  --output "$PPO_RUN" | jq -r .checkpoint)
DWM_CKPT=$(.venv/bin/wuji-dwm campaign download dwm-imagined-43 --checkpoint best \
  --output "$DWM_RUN" | jq -r .checkpoint)

.venv/bin/wuji-dwm evaluate "$PPO_RUN" --checkpoint "$PPO_CKPT" --forward --detailed --seeds 31000 31001 31002
.venv/bin/wuji-dwm evaluate "$DWM_RUN" --checkpoint "$DWM_CKPT" --forward --detailed --seeds 31000 31001 31002

.venv/bin/wuji-dwm play "$PPO_RUN" --checkpoint "$PPO_CKPT" --forward
.venv/bin/wuji-dwm play "$DWM_RUN" --checkpoint "$DWM_CKPT" --forward

MUJOCO_GL=egl .venv/bin/wuji-dwm video "$PPO_RUN" --checkpoint "$PPO_CKPT" --forward \
  --output "$PPO_RUN/rollout.mp4" --frames 1000
MUJOCO_GL=egl .venv/bin/wuji-dwm video "$DWM_RUN" --checkpoint "$DWM_CKPT" --forward \
  --output "$DWM_RUN/rollout.mp4" --frames 1000
```

Las curvas pueden usar el conteo total de interacciones físicas, que incluye las verificaciones y auditorías contabilizadas por el runner.

```bash
.venv/bin/python scripts/plot_runs.py "$PPO_RUN" "$DWM_RUN" \
  --metric valid-forward --x-axis total_physical_interactions --output outputs/comparison/valid.png
.venv/bin/python scripts/plot_runs.py "$PPO_RUN" "$DWM_RUN" \
  --metric forbidden --x-axis total_physical_interactions --output outputs/comparison/contact.png
.venv/bin/python scripts/plot_runs.py "$PPO_RUN" "$DWM_RUN" \
  --metric falls --x-axis training_seconds --output outputs/comparison/falls.png
```

El conteo en línea empieza con cada campaña. La comparación de coste acumulado debe contabilizar aparte las 25.600 transiciones de motor_cpu_v1 y las 65.366 transiciones válidas del conjunto manual usado para las etiquetas diferenciales, además de las simulaciones necesarias para generar las etiquetas. Los datasets de validación se cargan para medir el modelo.

Compara el desplazamiento de episodios completos y válidos antes de extender el presupuesto. Una mejora debe repetirse en semillas nuevas, sostener avance en los intervalos del episodio y conservar cero caídas y contactos prohibidos. También se registran carga por dedo, aterrizajes, duración del apoyo, desviación de la punta, deslizamiento y márgenes articulares. Una mejora válida debería desplazar la distribución de apoyo del medio y pulgar sin perder estabilidad. Para DWM, sigue además la fidelidad diferencial, la tasa de aceptación Warp y las divergencias de auditoría CPU. La meta de 0,8 m equivale a 0,04 m/s efectivos durante 20 s.

## Comprobaciones H100 y límites

El benchmark ejecuta pocas iteraciones por caso a 4.096, 8.192 y 16.384 entornos. Conserva tamaños de minibatch relativos y parámetros de optimización PPO. En DWM abrevia la calibración para incluir actualizaciones imaginadas. Separa la fase de medición de la evaluación completa final y de la serialización del checkpoint. La serialización se mide en el disco temporal del contenedor. El tiempo de commit de checkpoints en el volumen se instrumenta por separado en las campañas. El smoke test ejecuta tres actualizaciones en cada worker, en paralelo y con identidades distintas, para comprobar el ciclo gestionado.

```bash
modal run --write-result outputs/pipeline_benchmark.json cloud/modal_app.py::benchmark_pipelines
modal run --write-result outputs/pipeline_smoke.json cloud/modal_app.py::smoke_pipeline_campaigns
```

### Resultados medidos

| Método | Entornos | Transiciones/s | Actualizaciones/s | GPU media | Pico GPU GiB | Recolección s | Opt. actor s | Opt. DWM s | Eval. s / controles | Checkpoint s / MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO | 4.096 | 192.093 | 1,954 | 86,3% | 8,1 | 0,423 | 0,088 | 0,000 | 9,25 / 3.000 | 0,10 / 19,5 |
| PPO | 8.192 | 286.795 | 1,459 | 92,5% | 14,8 | 0,571 | 0,111 | 0,000 | 1,82 / 549 | 0,19 / 33,8 |
| PPO | 16.384 | 361.715 | 0,920 | 93,3% | 27,7 | 0,920 | 0,164 | 0,000 | 9,31 / 3.000 | 0,33 / 62,3 |
| DWM | 4.096 | 21.799 | 0,665 | 52,0% | 22,7 | 0,093 | 1,122 | 0,280 | 8,54 / 3.000 | 0,67 / 760,3 |
| DWM | 8.192 | 43.344 | 0,661 | 53,3% | 24,5 | 0,128 | 1,104 | 0,272 | 8,90 / 3.000 | 1,32 / 1.512,8 |
| DWM | 16.384 | 80.320 | 0,613 | 53,2% | 28,1 | 0,201 | 1,150 | 0,272 | 10,37 / 3.000 | 2,63 / 3.017,7 |

Se usan **4.096 entornos para ambos presets**. En PPO reproducen el tamaño del paper y ofrecen la mayor frecuencia de actualización con 8,1 GiB de pico muestreado. En DWM, pasar a 8.192 prácticamente duplicó la recolección y el tamaño de checkpoint sin aumentar las propuestas/s. El caso de 16.384 redujo las propuestas/s. La selección de DWM prioriza propuestas por segundo y por interacción en el presupuesto de investigación.

Las columnas por etapa son medias sobre cuatro iteraciones intermedias de siete. El tiempo de optimización del actor DWM incluye unos 0,32 s de verificación física por propuesta. La calibración del critic físico tomó alrededor de 0,006 s por iteración. Las evaluaciones que terminaron por caída usaron menos controles y pueden tener menor latencia. La memoria GPU procede de muestras de nvidia-smi y puede incluir asignaciones del pool de Warp. La compilación inicial de kernels y el checkpointing se excluyeron de la tasa estable. Se restauró y se ejecutó una actualización adicional a 4.096 entornos en ambos métodos.

El benchmark se ejecutó en NVIDIA H100 80GB HBM3 con digest de fuentes `9278fc4822f48e25a9f2c38e0e0800791007ad167775a6a01f3a5894c11949e1`. El JSON completo se guarda en `outputs/h100_pipeline_benchmark/results.json`.

El ensayo gestionado ejecutó tres actualizaciones por método en paralelo. PPO recolectó 9.216 transiciones y DWM 3.072. Ambos workers publicaron checkpoints separados y terminaron al alcanzar el límite de iteraciones. Se probaron consultas de estado, descarga de actores, evaluación CPU, generación de un vídeo y gráficos. En CPU, el actor PPO descargado avanzó 0,01197 m y el actor DWM terminó por caída. El ensayo comprueba funcionamiento e independencia con un presupuesto corto. La evidencia se guarda en `outputs/h100_pipeline_benchmark/campaign_smoke.json` y en su subdirectorio `smoke/`.

El rendimiento de estos ensayos cortos mide coste de cómputo, memoria e interacción con el simulador. La eficiencia de muestras, la deriva de políticas durante horas y la capacidad de superar el apoyo estancado requieren las campañas con presupuesto explícito.
