# Auditoría y refinamiento de la locomoción PPO

## Actores de referencia

La campaña `ppo-forward-43` registró 4.151 actualizaciones, 408.059.904 transiciones de recolección y 3.612,62 s de entrenamiento. La copia local en [outputs/ppo_locomotion/baseline/ppo-forward-43](../outputs/ppo_locomotion/baseline/ppo-forward-43) conserva 56 archivos del volumen, incluidos la configuración efectiva, las métricas, los tiempos de infraestructura, los informes CPU, el checkpoint final y los snapshots exactos de las iteraciones 3999 y 4150. `SHA256SUMS` verifica la copia. El actor aprobado está en `run/audits/iteration-3999-6cb0177f.pt` y en `run/cpu_best_checkpoint.pt`.

| MuJoCo CPU, nominal, 20 s a 0,05 m/s | Aprobado 3999 | Final 4150 |
| --- | ---: | ---: |
| Avance registrado por Modal | 0,827055 m | 0,820619 m |
| Avance reproducido localmente | 0,829525 m | 0,820378 m |
| Avance mínimo en un intervalo de 2 s | 0,08054 m | 0,07948 m |
| Caídas y contactos prohibidos en los substeps | 0 | 0 |
| Five-finger participation, geométrica | 0/3 | 0/3 |
| Non-nail participation, geométrica | 0/3 | 0/3 |
| Mean / worst-fingertip contact tilt | 31,51° / 65,78° | 31,65° / 65,54° |
| Worst-tip planting fraction geométrica | 9,11% | 8,84% |
| Worst-tip planting fraction bajo carga | 8,97% | 8,44% |
| Roll/pitch medio en V | +11,72° / +24,56° | +11,85° / +24,57° |
| Roll/pitch RMS en V | 12,19° / 25,21° | 12,30° / 25,22° |
| Roll/pitch máximo absoluto en V | 14,30° / 29,12° | 14,34° / 29,01° |
| Deslizamiento ponderado por carga | 8,21 mm/s | 8,66 mm/s |

Las semillas de evaluación 34043, 34044 y 34045 están fuera de la evaluación histórica. En condiciones nominales el actor es determinista y las tres repeticiones por checkpoint generan la misma trayectoria. Con las mismas semillas y randomización independiente de fricción y ganancia, ambos actores completaron dos episodios de 20 s. La semilla 34043 produjo 52 y 114 substeps prohibidos, respectivamente. La 34044 terminó por caída a 4,80 s en 3999 y 14,92 s en 4150. En 34045 ambos superaron 0,82 m con trayectoria legal. Las medias de avance de esta prueba de sensibilidad fueron 0,598 m y 0,720 m e incluyen las caídas. La diferencia de 2,47 mm entre la auditoría Modal y la reevaluación local del 3999 también aparece al ejecutar el evaluador anterior localmente.

| Dedo | Identidad en el MJCF | Aterrizajes geométricos 3999 / 4150 | Contacto 3999 / 4150 | Carga en cara dorsal 3999 / 4150 |
| --- | --- | ---: | ---: | ---: |
| Pulgar | `finger1_joint1…4`, `finger1_link4`, `finger1_tip_link_collision` (geom 12) | 0 / 0 | 1,7% / 1,7% | 0% / 0% |
| Índice | `finger2_joint1…4`, `finger2_link4`, `finger2_tip_link_collision` (geom 22) | 22 / 24 | 63,3% / 62,8% | 7,5% / 6,8% |
| Medio | `finger3_joint1…4`, `finger3_link4`, `finger3_tip_link_collision` (geom 32) | 26 / 26 | 39,5% / 39,6% | 99,6% / 99,4% |
| Anular | `finger4_joint1…4`, `finger4_link4`, `finger4_tip_link_collision` (geom 42) | 53 / 48 | 66,2% / 65,1% | 97,1% / 97,1% |
| Meñique | `finger5_joint1…4`, `finger5_link4`, `finger5_tip_link_collision` (geom 52) | 140 / 132 | 59,7% / 63,2% | 24,2% / 26,2% |

El pulgar parte plantado, se despega a los 0,34 s y aporta alrededor del 0,7% de la carga normal acumulada. Los mapas sitúan el apoyo del medio y anular en la cara dorsal del casco de colisión. La categoría lateral no aportó carga en los episodios nominales. El anular permanece por debajo de 64° y aun así carga sobre una cara dorsal. El umbral angular y la localización en el casco miden aspectos distintos. Los aterrizajes de un solo control cuentan en las métricas de participación. El historial de duración permite distinguirlos de apoyos sostenidos.

## Geometría, marco y mediciones

Cada DIP flexa sobre +Y y orienta el extremo +Z hacia el lado palmar +X. Se ajustó por separado en cada casco efectivo la normal de la cara palmar, con promedio por área de las caras con producto escalar ≥0,8 con el lado de flexión. `pad_axes_local` contiene los cinco vectores unitarios en el cuerpo distal. La elevación firmada es `asin((R_distal · eje_pad)_z)`. Una prueba de cinemática directa obtiene −90° con el pad abajo y +90° con la cara dorsal abajo, y verifica en ambos casos el lado expuesto del casco. Un barrido del DIP de −0,2 a +0,2 rad confirma el signo en los cinco dedos. El paper describe la métrica angular y el umbral, pero no publica los vectores numéricos de su escena Isaac. [§VI-A y figuras 4 y 5 del paper](https://arxiv.org/html/2609.17172v1#S6.SS1).

El informe de geometría compara el soporte direccional de las mallas visibles con el casco compilado por MuJoCo en 4.096 direcciones por geometría distal. La mayor discrepancia de las puntas es 0,0634 mm y la mayor del conjunto distal es 0,1124 mm, en la carcasa del pulgar. Esta medición compara la envolvente que ve el suelo, sin certificar la forma de concavidades visuales. Las coordenadas de los contactos se toman de `mjContact.pos` o del registro de Warp. Para el mapa de superficies, se reconstruye el punto del lado de la malla a partir del punto medio y la distancia firmada. Entre las caras incidentes del casco se toma la que mejor enfrenta al suelo y se clasifica su normal como palmar, distal, lateral, dorsal o proximal. Las aristas quedan sujetas a esa convención local. Las fuerzas y el deslizamiento son muestras a 50 Hz. La tabla de carga por cara integra esas muestras en el tiempo. Contactos prohibidos y caídas se comprueban también en los cuatro substeps físicos.

La postura `mi_postura_viable` se mantuvo 4 s con los actuadores de la escena fija. Los cinco dedos tuvieron contacto terminal y ninguno usó una geometría prohibida. Las fuerzas en orden pulgar–meñique fueron 1,877 / 0,680 / 0,105 / 1,434 / 0,496 N. Los contactos nominales se ubican en el extremo distal de cada pad. El error máximo de los cinco sites frente a sus referencias en V fue 40,3 nm y la dirección longitudinal difirió 0,0000084° de la construida desde la palma hacia el centroide distal de índice a meñique. V está nivelado en esa postura y rota con la palma. La escena conserva la calibración física local y su masa de aproximadamente 0,468 kg. El paper usa 0,818 kg en hardware, incluye un módulo dorsal de 80 g y calibra ganancias, fricción, retardo y velocidad articular. [§III-C y §IV-B del paper](https://arxiv.org/html/2609.17172v1#S3.SS3).

La evaluación usa dos series de contacto con el mismo código de resumen para CPU y Warp.

- **Geométrica.** Entrada en contacto tras una muestra sin contacto. El apoyo presente al reset no cuenta como aterrizaje. Five-finger participation requiere al menos tres aterrizajes y contacto durante al menos el 5% de la duración prevista para cada dedo. La variante non-nail conserva los aterrizajes y aplica `tilt < 64°` a la condición de tiempo. Los promedios de tilt usan los controles de contacto de cada dedo. Worst-tip planting fraction es el mínimo entre dedos con contacto de la proporción bajo 64°. Las fracciones y los valores sin contacto se conservan por dedo.
- **Bajo carga.** Usa el contacto geométrico con fuerza normal total estrictamente mayor que 0,15 N y recalcula las métricas. Para lift y direction se mantiene la compuerta histórica que considera carga desde 0,15 N inclusive. [Medidas de §VI-A y compuertas de §IV-B](https://arxiv.org/html/2609.17172v1#S6.SS1).

En 128 controles emparejados con restauración del estado CPU y acciones iguales, MuJoCo CPU y Warp en CPU coincidieron en 640/640 comparaciones de contacto geométrico y de carga y en todos los eventos de seguridad. Hubo una diferencia de multiplicidad de puntos. Entre puntos comparables la máxima desviación local fue 0,024 µm y no hubo cambios de clase de cara. Los máximos fueron 0,000221 N en normal, 0,000163 N en tangencial, 0,00268 mm/s en deslizamiento y 0,000042° en tilt. En rollouts nativos Warp de 20 s, 3999 y 4150 recorrieron 0,828385 m y 0,819503 m sin contactos prohibidos ni caídas. El worst-tip planting fue 9,28% y 8,91%. La comparación local de Warp se hizo en CPU por incompatibilidad del controlador CUDA. El script admite `--device cuda:0` para repetirla en un host compatible.

## Experimentos PPO

| Variante | Footprint | Direction | Lift inicial → final |
| --- | ---: | ---: | ---: |
| Baseline/F30 | −30 | −0,5 | 6,25 → 0,625 |
| F60 | −60 | −0,5 | 6,25 → 0,625 |
| F99 | −99 | −0,5 | 6,25 → 0,625 |
| D0 | −30 | 0 | 6,25 → 0,625 |
| L2 | −30 | −0,5 | 12,5 → 1,25 |
| F60-D0 | −60 | 0 | 6,25 → 0,625 |

Footprint usa distancias base-relativas en V en metros y la anisotropía 0,25/1/1. El coste es cuadrático con signo negativo. Lift aplica un EMA complejo a la velocidad vertical relativa en V, con actualización de fase a 50 Hz, frecuencia de 1 a 3,5 Hz según comando, reinicio por episodio o cambio de comando y peso constante durante 18.000 controles por entorno, seguido de un decaimiento geométrico de 36.000 controles. Direction penaliza el componente contrario al comando en m/s durante el vuelo con comando de al menos 0,02 m/s. Las velocidades de punta se aproximan mediante diferencias finitas entre controles consecutivos. El retorno del repositorio multiplica la suma de los términos por 0,02 s. Los presets reproducen el comando fijo y la interfaz de la campaña local, con historia de 392 entradas, política tanh-normal, 24 controles por entorno y actualización, cinco épocas y cuatro minibatches. El paper entrenó 8.000 iteraciones con 4.096 entornos, 12 semillas y distribución de comandos, y evaluó cada actor en 256 episodios randomizados. [§IV-A, §IV-B, §VI-A y figuras 3–5](https://arxiv.org/html/2609.17172v1#S4).

F60 es la primera comparación. La figura 5 muestra que duplicar footprint mejoró el asentamiento del peor dedo frente a duplicar lift y que la participación media alcanzó su máximo a 2×. F99 permite estudiar si mejora más el asentamiento a costa de participación. D0 prueba la retirada de direction por separado. F60-D0 queda para después de las variantes individuales. [§VI-A y figuras 4 y 5](https://arxiv.org/html/2609.17172v1#S6.SS1).

`campaign refine` inicia una campaña nueva con configuración congelada y el worker `train_ppo`. Carga el actor con normalizador después de crear el entrenador, verifica los hashes de pesos, postura y MJCF, y conserva la procedencia en la configuración y en los checkpoints. El checkpoint 3999 tiene `actor`, `config` e `iteration`. El critic y Adam se inicializan para estimar la recompensa de la campaña nueva. La exploración arranca con `log_std = −2`, igual para F30 y F60. Se conserva la edad de 99.624 controles por entorno de la campaña de origen como desplazamiento del curriculum. Los contadores de datos y presupuesto de la nueva campaña empiezan en cero. Lift arranca en 0,625 y yaw en 0,5. Una reanudación de la nueva campaña restaura su entrenamiento completo.

La prueba de 96 transiciones por brazo registró KL≈68,9 con el LR de entrenamiento desde cero. Separé los grupos de Adam para conservar 0,001 en el critic nuevo y arrancar el actor en 0,000001 con adaptación entre 0,0000001 y 0,000003. Con esta receta la primera KL quedó entre 0,0116 y 0,0144 en pruebas de 4 y 32 entornos para ambos brazos. Tras una actualización con cuatro entornos, F30 recorrió 0,826887 m y F60 recorrió 0,825892 m, sin caídas ni contactos prohibidos. El peor asentamiento fue 10,13% y 10,47%, respectivamente. El pitch medio siguió cerca de 24,63° y el pulgar siguió sin aterrizar. Se verificó la igualdad exacta de los pesos y del normalizador al inicializar y se recuperó el F60 hasta la segunda actualización. Los resultados de una sola actualización verifican el arranque. El desempeño de calidad sigue pendiente de la ablación completa. [Resultados locales](../outputs/ppo_locomotion/smoke_conservative/verification.json) · [Gráficas de la prueba corta](../outputs/ppo_locomotion/smoke_conservative/plots).

La auditoría CPU mantiene dos selecciones. La selección por desplazamiento exige episodios legales y completos. La de calidad exige además ≥0,8 m en cada episodio nominal. Ordena por participación non-nail, participación de cinco dedos, el mínimo por dedo de contacto non-nail, asentamiento del peor dedo, roll/pitch RMS y deslizamiento. Se puntúan la marcha y sus contactos observados, sin secuencia de apoyo prescrita. La evaluación randomizada se reporta aparte para medir sensibilidad.

## Extensiones de orientación

En 20 s nominales, los actores integraron aproximadamente +19,36 de tracking, +9,72 de yaw, −1,15 de footprint, +0,12 de lift y −0,055 de direction. En las mismas trayectorias F60 llevaría footprint a aproximadamente −2,30. Los términos opcionales de orientación están fuera de los seis presets activos y tienen peso cero. Si el pitch sigue alto después de F60, `body_tilt_weight` aplica una bisagra cuadrática al exceso de la norma horizontal de gravedad en V sobre el seno de `body_tilt_tolerance_deg`. Vale cero en la postura calibrada y es independiente de yaw. `pad_tilt_weight` aplica una bisagra suave al exceso del seno de la elevación palmar sobre el seno de `pad_max_elevation_deg`, multiplicada por una carga normal creciente y saturable. El término vale cero en vuelo. En el 3999, el coste integrado por unidad de peso sería −2,89 con tolerancia corporal de 5° y −8,83 con tolerancia distal de 15° y saturación a 1 N. La clasificación de superficies sigue siendo necesaria porque una elevación aislada no distingue todos los contactos laterales de los distales. El umbral de 64° permanece en evaluación. Los pesos quedan pendientes de comparar F30 y F60. Una sonda verificó el cero corporal en nominal e incluso al variar yaw, y el cero distal al perder la carga. [Sonda CPU y Warp](../outputs/ppo_locomotion/posture_probe.json).

## Operación en Modal

Desde la raíz del repo, despliega la aplicación existente antes de ejecutar los nuevos comandos. El protocolo de llamada de los presets nuevos requiere la versión actual del worker. Conserva `WUJI_WANDB_SECRET` si esa variable está configurada en tu despliegue. [Modal CLI deploy](https://modal.com/docs/cli/latest/deploy).

```bash
.venv/bin/modal deploy cloud/modal_app.py

budget=0.25
updates=500
seed=2043

.venv/bin/wuji-dwm campaign refine ppo-f60-refine-2043 \
  --source-campaign ppo-forward-43 --config ppo_locomotion_f60 \
  --seed "$seed" --hours "$budget" --max-iterations "$updates" \
  --segment-minutes 15 --checkpoint-minutes 2

.venv/bin/wuji-dwm campaign refine ppo-f30-control-2043 \
  --source-campaign ppo-forward-43 --config ppo_locomotion_baseline \
  --seed "$seed" --hours "$budget" --max-iterations "$updates" \
  --segment-minutes 15 --checkpoint-minutes 2
```

Los dos brazos comparten actor, semilla, límites de tiempo y de actualizaciones, y política inicial de exploración. El worker usa H100 y procesa las campañas PPO en serie. Para comparaciones desde cero, elige la duración y el límite según tu presupuesto y usa los mismos valores para todos los brazos de cada semilla.

```bash
scratch_budget=0.25
scratch_updates=500
variant=f60
.venv/bin/wuji-dwm campaign start "ppo-${variant}-scratch-2043" \
  --config "ppo_locomotion_${variant}" --seed 2043 \
  --hours "$scratch_budget" --max-iterations "$scratch_updates" \
  --segment-minutes 15 --checkpoint-minutes 2
```

Los sufijos disponibles para `variant` son `baseline`, `f60`, `f99`, `d0`, `l2` y `f60_d0`. Usa `baseline` para el F30 desde cero.

```bash
campaign=ppo-f60-refine-2043
.venv/bin/wuji-dwm campaign status "$campaign" --watch
.venv/bin/wuji-dwm campaign stop "$campaign"
.venv/bin/wuji-dwm campaign recover "$campaign"
.venv/bin/wuji-dwm campaign resume "$campaign" --hours 0.10 \
  --segment-minutes 6 --checkpoint-minutes 2

destination="outputs/ppo_locomotion/${campaign}"
.venv/bin/wuji-dwm campaign download "$campaign" --checkpoint cpu --output "$destination"
.venv/bin/wuji-dwm campaign download "$campaign" --checkpoint quality --output "$destination"
.venv/bin/wuji-dwm campaign download "$campaign" --checkpoint final --output "$destination"
.venv/bin/wuji-dwm campaign evaluate "$campaign" --checkpoint final
```

Ejecuta los comandos de operación según el estado de la campaña. Usa `recover` si el estado indica un fallo recuperable en la llamada. `resume` añade tiempo desde un estado terminal dentro del tope de iteraciones congelado. `download --checkpoint quality` se habilita cuando hay un resultado CPU que cumple el objetivo físico. Si el informe del último actor llegó después de terminar el worker, la descarga también considera ese informe publicado. `--source-checkpoint` permite indicar un checkpoint concreto al crear un refinamiento distinto.

## Evaluación, gráficas y visor

```bash
base=outputs/ppo_locomotion/baseline/ppo-forward-43/run
out=outputs/ppo_locomotion
tool=scripts/ppo_locomotion.py
.venv/bin/python "$tool" evaluate "$base/cpu_best_checkpoint.pt" --output "$out/cpu/best"
.venv/bin/python "$tool" evaluate "$base/final_checkpoint.pt" --output "$out/cpu/final"
.venv/bin/python "$tool" evaluate "$base/cpu_best_checkpoint.pt" \
  --randomized --output "$out/cpu_randomized/best"
.venv/bin/python "$tool" evaluate "$base/final_checkpoint.pt" \
  --randomized --output "$out/cpu_randomized/final"
.venv/bin/python "$tool" geometry --output "$out/geometry.json" --figure "$out/plots/calibration.png"
PYTHONPATH=outputs/repositories/mjlab_research/src .venv/bin/python "$tool" parity \
  "$base/cpu_best_checkpoint.pt" --device cpu --steps 128 --output "$out/parity.json"

.venv/bin/python "$tool" evaluate "$destination/cpu_best_quality_checkpoint.pt" \
  --output "$destination/quality"
.venv/bin/python "$tool" plot "$out/cpu/best/seed-34043.npz" \
  "$destination/quality/seed-34043.npz" \
  --labels PPO-3999 F60 --output "$destination/plots"

.venv/bin/python "$tool" visualize "$base/cpu_best_checkpoint.pt"
MUJOCO_GL=egl .venv/bin/python "$tool" visualize "$base/cpu_best_checkpoint.pt" \
  --output "$out/best_overlay_8s.png" --at-seconds 8
MUJOCO_GL=egl .venv/bin/python "$tool" visualize "$destination/cpu_best_quality_checkpoint.pt" \
  --output "$destination/quality-overlay.mp4"
```

El visor usa naranja para los ejes palmares, magenta para las puntas nominales, cian para las fuerzas normales y RGB para V. La flecha blanca apunta a la vertical mundial. Los NPZ guardan la serie de fuerza normal y tangencial, posición, deslizamiento, roll/pitch, tilt, desplazamiento y los puntos de contacto en mundo y en cuerpo distal. También guardan la identidad de la geometría, la distancia firmada y los términos instantáneos del reward. Las gráficas incluyen evolución global, series por dedo y mapas XZ/YZ locales. Los informes y las gráficas de los dos actores originales están en [outputs/ppo_locomotion](../outputs/ppo_locomotion).

## Estado de verificación

Se verificaron los hashes de los 56 archivos recuperados, las auditorías CPU originales, los rollouts con y sin randomización, las gráficas y el visor offscreen. La prueba de paridad empleó Warp en CPU. La verificación CUDA local quedó omitida por incompatibilidad del controlador. La campaña original sólo se leyó. Las pruebas de refinamiento fueron locales y breves. El despliegue y las campañas H100 quedan bajo control del operador.
