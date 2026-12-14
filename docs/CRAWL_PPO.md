# Reproducción PPO de Fingers as Legs · 13 de diciembre de 2026

**Estado.** Baseline independiente preparado para entrenar desde cero. La prueba corta verifica la implementación. La marcha a 8.000 iteraciones y la transferencia al hardware siguen pendientes. DWM y recuperación quedan fuera del experimento.

## Qué cambia y qué sigue incierto

Revisé el [artículo v1](https://arxiv.org/html/2609.17172v1), las [figuras del PDF](https://arxiv.org/pdf/2609.17172v1), el [proyecto de ETH](https://srl-ethz.github.io/website-fingers-as-legs/) y fotogramas del [vídeo de los autores](https://srl-ethz.github.io/website-fingers-as-legs/assets/research-film.mp4). La demostración ilustra postura, marcha, giro, recuperación y manipulación. No encontré allí escena Isaac, pesos, calibración por articulación ni código de muestreo.

| Evidencia | Diagnóstico y decisión |
|---|---|
| §III-A y fig. 2 | El [MJCF v1.0.2](https://github.com/wuji-technology/wuji-hand-description/blob/63d2785932eb5b91523e44222f5d0bcffbce1e74/mjcf/right.xml) de base fija carece de inercial de palma. Al liberarla, MuJoCo infiere 115,951 g y la mano suma 468,051 g. El [URDF emparejado](https://github.com/wuji-technology/wuji-hand-description/blob/63d2785932eb5b91523e44222f5d0bcffbce1e74/urdf/right.urdf) da 217,9 g y CoM (−2,9795, 0,45572, 36,654) mm. Se importa su tensor completo. Total 570 g, dentro de los [580 ± 10 g sin cables de WUJI v1](https://docs.wuji.tech/docs/en/wuji-hand/v1/overview). |
| Colisiones y masa | Los cinco tip links fijos de 4 g ya estaban incluidos en link4. La fusión rígida del URDF corrige diferencias de CoM de 0,83 a 1,55 mm y los tensores. Se contrastan los 21 cuerpos por ejes paralelos. Permanecen las mallas, cascos, exclusiones, 20 ejes y la intersección de límites de articulación y actuador. El [análisis de cascos](PPO_LOCOMOTION.md) mide desviación máxima de 0,0634 mm en las puntas. |
| Revisiones | El [repositorio oficial fijado](https://github.com/wuji-technology/wuji-description/tree/4feaeb69bac8e06325b090abfbb3d784a5a9194a) da 518,06 g en hand/body, 526,61 g con soft y 687,8 g en Hand 2.1/2.2 sin cubierta. El STEP simplificado de la mano derecha con puntas temporales no aporta una distribución de masas trazable al ejemplar de ETH. Faltan **168 g** para los 738 g publicados. No se añade lastre. El módulo de 80 g se aproxima por una masa puntual en el CoM de la palma con inercia diagonal de 10⁻⁸ kg·m². El centro dorsal real y su tensor quedan sin identificar. Total cargado 650 g frente a 818 g. |
| Tablas II y III | Se ensaya 18,7× sobre kp local (2, 2, 1, 0,8) por dedo. La base Isaac del factor 15–22× y su reparto son desconocidos. Se conservan armature 0,005, damping 0,05 y frictionloss 0,01 del MJCF. Dominan los límites articulares de esfuerzo (0,6/0,6/0,3/0,3 N·m pulgar, 1/0,2/0,3/0,3 restantes) sobre los de actuador (3/3/1,5/1). Se escala el límite efectivo. Falta conversión de 1 A a torque. |
| Contacto | Antes el suelo de 0,88 truncaba la aleatorización inferior por la [regla de máximo de MuJoCo](https://mujoco.readthedocs.io/en/stable/modeling.html#contact-parameters). Ahora la punta tiene prioridad superior, μ nominal absoluto 0,88 y μ aleatorio uniforme 0,30–1,30. Los tres arrastres 0,80–0,97 describen mediciones. Las componentes torsional y de rodadura quedan constantes. MuJoCo condim 3 aproxima el contacto de Isaac. |

### Referencia y control

[§IV-B y fig. 3](https://arxiv.org/html/2609.17172v1#S4.SS2). Los targets originales de `mi_postura_viable` perdían medio y meñique con la rigidez aumentada (3,647 / 0,467 / 0 / 2,263 / 0 N). Se usaron las posiciones reales guardadas en esa misma postura, recortadas a límites, desde su pose de aparición. Tras 800 substeps con 80 g, [la calibración](../configs/env/crawl_stance.json) guarda raíz, articulaciones, polígono, CoM y cinco referencias. Fuerzas pulgar–meñique de **2,473 / 0,718 / 0,608 / 1,146 / 1,431 N**, margen del CoM **39,48 mm**, elevaciones de pad −8,96° / −3,03° / −15,08° / −10,98° / −8,40°. Es equilibrio estático.

El heading usa el centroide de los orígenes de link4 de índice a meñique menos la palma, proyectado en horizontal. Los sites están a 26,72–28,32 mm y cambiarían el heading −1,71°. Para footprint se usan los sites, coincidentes con las uniones fijas de punta del URDF. El artículo no precisa ese punto geométrico con más detalle. V sigue qB ⊗ qoff, nivelado sólo en nominal. La referencia articular del actor es la posición asentada, distinta del target fijo.

[§III-B, tabla I y §IV-A](https://arxiv.org/html/2609.17172v1#S3.SS2). Antes se aplanaban frames y ambas redes heredaban LayerNorm/GELU. Ahora son MLP ELU, actor 512/256/128 y crítico 256/128/64 (tamaños del crítico inferidos de §V). Ocho muestras antiguas a nuevas **por término** en orden q relativa, gravedad y ω en palma, salida recortada previa, comando V. El comando se agrupa en un vector de tres. Normalización aprendida durante PPO y fija en inferencia. El crítico de 430 entradas recibe las 392 del actor, pose y velocidades de raíz (13), torque aplicado (20, antes ausente) y cinco fuerzas normales agregadas. El artículo no precisa si usa vectores completos. Se excluyen fase y parámetros internos del simulador.

PPO conserva la log-probabilidad de la muestra gaussiana latente. El actor determinista recorta la media. Sólo el controlador aplica tanh, con incremento 0,06 rad, saturación articular, retardo de 20 ms frente a ≈19 ms medidos y filtro exponencial de 3 Hz a 50 Hz. El recorte ±3 es una elección local que permite 0,05970 rad frente al máximo anterior de 0,04570. No se publican distribución ni límite de recorte. En rampa sin gravedad ni contacto, dedo medio, acción +3, intervalo 100–240 ms, PIP/DIP dieron 2,860/2,877 rad/s y abducción 2,839 rad/s desde −0,35 rad. La tabla II da 2,8/2,5. Persiste un exceso en abducción. El ensayo local tiene otras condiciones de carga.

### Objetivo y diseño experimental

- Ecuación 1. Cada entorno captura sus cinco posiciones relativas en V en la primera recompensa y las conserva entre resets y reanudaciones. Coste −30 Σ(0,25 Δx² + Δy² + Δz²), en metros. Antes se compartía una constante de archivo.
- Ecuación 2. Se sustituyó la diferencia entre controles por velocidad instantánea de site relativa a la base rotante, restando el movimiento rígido en el mismo punto. Fase módulo 2π, frecuencia lineal saturada 1–3,5 Hz entre 0,02 y 0,16 m/s, EMA compleja con exp(−iφ) y α=0,02/0,32. Se suman 0,015 por smoothstep cúbico entre 0,005 y 0,015 m/s sólo en vuelo (<0,15 N), con carga previa desde el último ciclo y velocidad comandada ≥0,02 m/s. Direction usa −0,5 por la parte negativa de la proyección planar en vuelo con igual umbral de velocidad. Al remuestrear se borran fase, EMA y memoria.
- Se conservaron exp(−error²/ancho²) con anchos 0,10 y 0,225, pesos +1 y 0→+0,5. Contacto ajeno a punta y palma −1 binario. Costes cuadráticos de vz −2, ωxy −0,05, cambio de acción −0,01, torque −2,5e−5 y aceleración −2,5e−7. Suma por 0,02 s. Forma exacta del kernel, reducción de contactos, diferencia de velocidad articular a 50 Hz e integración temporal son convenciones locales compatibles con los datos disponibles. Sin términos propios activos. Palma, |roll|>35° o |pitch|>30° en V terminan. Timeout a 20 s con bootstrap. La auditoría adicional revisa cuatro substeps por control.
- `crawl_base` usa 4.096 entornos, 8.000 actualizaciones de 24 controles, cinco épocas, cuatro minibatches, clip 0,2, γ 0,99, λ 0,95, entropía 0,005 y LR adaptativo inicial 10⁻³. El objetivo KL 0,01 y log σ inicial −0,7 son locales. Yaw entra tras 18.000 controles por entorno. Lift permanece en 6,25 hasta entonces y decae geométricamente hasta 0,625 en 36.000 controles más. Cada reset muestrea independientemente vx de 0 a 0,16 m/s, vy de −0,16 a 0,16 m/s y yaw de −0,45 a 0,45 rad/s. Se asume uniforme. El artículo menciona remuestreo sin publicar cadencia. El preset sólo remuestrea al reset.
- Como interpretación de las fases, ambas varían fricción, ganancia entre ×0,78 y ×1,22 y esfuerzo entre ×1 y ×1,5 por entorno y episodio. La primera usa mano sola con referencia calibrada bajo carga. `crawl_adapt` añade 80 g y desplaza el CoM ±10 mm en x/y y ±15 mm en z de V nominal. Continúa 5.000 actualizaciones con pesos, estadísticas, Adam y exploración del final de la base y curriculum maduro. Los rangos de masa y CoM de palma y bias IMU no están publicados. Se implementaron `palm_mass_range`, `palm_com_radius_m` y `gyro_bias_radius` con valores neutros, sin fabricar amplitudes ni un modelo de deriva.

## Comprobaciones y criterios

- **Histórico intacto.** 56/56 hashes de `ppo-forward-43` correctos. Se conservan [3999, final y refinamientos](PPO_LOCOMOTION.md), incluidos los 0,829525 m, la pérdida del pulgar a 0,34 s y el apoyo dorsal del medio y anular. En la traza 34043, después de 0,34 s el pitch en V fue 24,98° de media, σ 4,73°, con 91,86 % de muestras por encima de 20° y fuerza del pulgar siempre nula. Hay un sesgo persistente superpuesto a oscilaciones. La coincidencia temporal no demuestra causalidad. Footprint puede seguir siendo pequeño aunque todo el conjunto palma–pulgar se incline. Tras 500 actualizaciones y 49.152.000 transiciones cada uno, F30 y F60 acabaron en 0,765920 y 0,756098 m con cero aterrizajes del pulgar. Se preservan como refinamientos históricos.
- **Pruebas.** 72 pasaron y una CUDA local se omitió (driver 12.2, Warp exige 13). Dos actualizaciones Warp CPU seguidas o reanudadas dieron diferencia máxima cero en el actor y sus estadísticas. En 120 controles emparejados de MuJoCo CPU frente a Warp CPU, 600/600 coincidencias geométricas y bajo carga, cero discrepancias de seguridad, multiplicidad y clasificación de superficie. Máximos de 0,00388 N en fuerza normal, 0,0258 mm/s de deslizamiento y 0,000389° de tilt. ONNX FP32, una muestra de 392 entradas por inferencia, máximo error absoluto 7,45×10⁻⁹ frente a PyTorch en 16 controles. No se probó la Pi.
- **[H100 en Modal](https://modal.com/apps/murobotics-ai-9230/main/ap-zGofff3avH02l6Ab6UxPI8).** Una actualización desde cero, 98.304 transiciones, 20 pasos Adam, loss −0,08180 y KL 0,01320. La sonda de adaptación verificó reset parcial y valores finitos en ocho entornos. El preflight usa un directorio temporal. No se desplegó ni inició una campaña.
- **Evaluación.** Se evalúa el actor final por semilla. El benchmark local proyecta el desplazamiento sobre el heading inicial. Task speed promedia la velocidad instantánea en V proyectada sobre la dirección comandada, primero por episodio y luego entre episodios. Cada dedo necesita tres aterrizajes y 5 % de tiempo de contacto. La variante non-nail cuenta sólo tilt <64° para el tiempo. Worst-tip planting toma el mínimo de las fracciones bajo 64° entre dedos con contacto. Los ejes de pad son estimaciones locales. El clasificador geométrico de superficie es independiente. Se reportan también carga >0,15 N, fuerzas, deslizamiento, roll/pitch, pitch con y sin carga del pulgar y contactos prohibidos. La auditoría local conserva como denominador 20 s para participación tras una caída. Las velocidades se miden durante la supervivencia.

### Resultado de la sonda local, sin convergencia

Actor ELU inicializado desde cero con semilla 42, una actualización en Warp CPU con 4 entornos × 24 controles, LR 0,001 y KL 0,09665. Se evaluó ese mismo actor en MuJoCo CPU. **Estas cifras sólo validan la medición.** La H100 usó otra ejecución y su actor temporal no se reutilizó.

| Protocolo | Velocidad proyectada | Caídas | Supervivencia media | Cinco dedos / non-nail | Tilt medio / peor | Plantado del peor dedo |
|---|---:|---:|---:|---:|---:|---:|
| 256 aleatorios, semilla 34043 | −2,15 cm/s | 123/256 | 11,33 s | 24,22 % / 23,83 % | −11,26° / 17,74° | 95,80 % |
| Fijo 0,05 m/s, horizonte 20 s | −0,43 cm/s | 1/1 | 2,40 s | 0 % / 0 % | −7,81° / 8,89° | 100 % |

La tabla usa contacto geométrico y 5 % de la duración observada (`observed_*`). Con los 20 s exigidos por la auditoría, la participación aleatoria baja a 14,84 % / 14,45 %. Hubo 418.086 substeps prohibidos en total en los 256 episodios, con deslizamiento medio ponderado de 9,29 mm/s. En fijo la mano retrocedió 0,01697 m, con 1/9/7/25/0 aterrizajes, pitch medio +3,90°, 11,15 mm/s de deslizamiento y cero substeps prohibidos. El alto porcentaje de plantado sólo describe los intervalos con contacto. Una caída temprana puede coexistir con 100 %. [Informe local completo](../outputs/crawl_elu_verification/eval/report.json) y [paridad](../outputs/crawl_elu_verification/parity.json) en el workspace, fuera de Git.

## Ejecución desde la raíz de WujiHand_DWM

Con dependencias y assets preparados, perfil Modal existente y la misma configuración de secretos que el despliegue actual. El repositorio incluye la calibración. Si se regenera, hacerlo antes de desplegar. Las horas son topes operativos elegidos localmente.

```bash
source .venv/bin/activate
export PYTHONPATH=src:outputs/repositories/mjlab_research/src
python scripts/calibrate_crawl.py
OMP_NUM_THREADS=1 pytest -q
modal run cloud/modal_app.py::preflight --config crawl_base --mode crawl_smoke
modal deploy cloud/modal_app.py

seed=43
run=crawl-base-$seed
wuji-dwm campaign start "$run" --config crawl_base --seed "$seed" --hours 6 \
  --max-iterations 8000 --segment-minutes 60 --checkpoint-minutes 10
wuji-dwm campaign status "$run" --watch
```

Comprobar 8.000 actualizaciones (índice final 7999) y 786.432.000 transiciones. Si sólo se agotó el presupuesto, continuar con `wuji-dwm campaign resume "$run" --hours 2`. La aplicación sigue siendo `wuji-hand-dwm`, volumen `dwm-emb1-evaluation`, worker `train_ppo`.

```bash
out=outputs/crawl/$run
wuji-dwm campaign download "$run" --checkpoint final --output "$out"
python scripts/evaluate_crawl.py "$out/final_checkpoint.pt" --episodes 256 \
  --seed 34043 --output "$out/eval"
python scripts/ppo_locomotion.py parity "$out/final_checkpoint.pt" --device cpu \
  --steps 128 --output "$out/parity.json"
python scripts/export_crawl.py "$out/final_checkpoint.pt" --output "$out/actor.onnx"
```

El exportador requiere ONNX y ONNX Script. Incluye normalizador y recorte. El JSON adjunto define la interfaz del controlador externo. El evaluador guarda `report.json` y una traza NPZ de cada protocolo. El ranking local por desplazamiento no selecciona el actor de la comparación científica.

Sólo para la segunda fase tras completar la primera con la misma semilla, sin usar `campaign refine` ni checkpoints históricos.

```bash
wuji-dwm campaign start "crawl-adapt-$seed" --config crawl_adapt \
  --crawl-source "$run" --seed "$seed" --hours 4 --max-iterations 5000 \
  --segment-minutes 60 --checkpoint-minutes 10
```

[§VI-A, figs. 4–5](https://arxiv.org/html/2609.17172v1#S6.SS1). Para una comparación completa, usar las mismas doce semillas de entrenamiento en cada brazo y una semilla de evaluación con 256 episodios por actor. Los identificadores originales no se publicaron. Si persisten los defectos, repetir el bloque de inicio y evaluación con nombres distintos y los presets independientes `crawl_f60` (−60), `crawl_d0` (sin direction), `crawl_f99` (−99) y `crawl_l2` (lift ×2 en todo el curriculum). Comparar las 8.000 iteraciones previas a la adaptación. F60 prioriza apoyo del peor dedo frente a L2 y D0 prueba la mejora de participación observada al retirar direction. Sin combinaciones, recuperación ni penalizaciones propias de orientación.
