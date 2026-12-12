# Auditoría e identificación física — 12 de diciembre de 2026

La meta de 0,8 m en 20 s **no está conseguida**. Este trabajo conserva un único
modelo residual de dinámicas, sus normalizadores y el checkpoint CPU compatible.
No se utiliza PPO, imitación ni profesor en los experimentos de esta auditoría.
Las configuraciones PPO anteriores permanecen como material histórico.

Base inspeccionada: `542ec17f096961734d3d73ff347f89838afcc6d6`. Los manifests
registran también el hash de los fuentes ejecutados, porque esta auditoría añade
código sobre esa base. El hash del deployment incluye fuentes, scripts y configs.

## Evidencia anterior y postura

Se revisaron los commits, configuraciones, artefactos y módulos `env`, `mjlab_env`,
`models`, `learners`, `runner`, `replay_buffer`, `reward`, `kinematics`, validación,
preentrenamiento, probes y aplicación Modal. La batería inicial pasó 34 pruebas,
con una prueba GPU omitida. Esto no validaba los contactos durante transferencias.

El hash del preentrenamiento existente es
`d6f52569757756dd2957c99bb619acca22033ec5b63e49980771351d4e1a729c`.
Tiene versión de dinámica 4 y coincide con los hashes de postura y MJCF. Se cargó
sin reinicializar las estadísticas de normalización.

`nominal_stance.json` contiene exactamente los targets articulares de
`mi_postura_viable.json`, con su calibración asentada. No se cambió la morfología,
fricción, actuadores ni lista de contactos permitidos. La calibración existente
registra cinco contactos geométricos y cuatro apoyos con fuerza >=0,15 N; el dedo
medio está por debajo de ese umbral. Por ello, la descripción «pulgar/meñique» no
se interpreta como una obligación de eliminar otros contactos físicos existentes.

Se reevaluó `20261207T020833Z_23ec2403/final_checkpoint.pt` desde la postura
calibrada, comando 0,05 m/s, sin ruido y durante 20 s. Las tres semillas 31000–31002
produjeron el mismo resultado determinista: **0,142542 m**, sin terminación por
caída, pero **886/1000 pasos con contactos prohibidos**. Con randomización
desactivada, cambiar la semilla no introduce por sí solo variación física.

Diagnóstico CPU por geometría de ese rollout:

| Segmento | Contacto permitido | Fuerza normal media | Fracción con contacto |
|---|---|---:|---:|
| Punta del pulgar | Sí | 0,770 N | 0,392 |
| `finger2_link2` | No | 1,602 N | 0,601 |
| `finger3_link3` | No | 0,646 N | 0,773 |
| Punta del meñique | Sí | 1,034 N | 0,842 |

También hay contactos menores de otras falanges. Las medias de fuerza por sí
solas no identifican causalmente qué dedo produce avance: fuerzas de frenado,
propulsión y redistribución de carga pueden compensarse. El JSON completo incluye
fuerzas en mundo y su proyección sobre el comando inicial. El vídeo histórico se
inspeccionó y se volvió a renderizar con cámara cercana; la vista original lejana
no permitía certificar apoyo exclusivo en puntas.

## Implementaciones originales estudiadas

`python scripts/download_dependencies.py --research` obtiene fuentes oficiales
en `third_party/`, ignorado por Git, sin modificar los repositorios. El modo normal
conserva `outputs/repositories` para los assets y la dependencia editable de mjlab.
Los repositorios de estudio no se instalan en la imagen GPU.

| Fuente | Archivo/clase estudiada | Aplicación y límite |
|---|---|---|
| SuperMimic, `5fb92297` | `learners/wm_learner.py`, `learners/policy_learner.py`, `replay_buffer.py`, `learner_utils.CapturedUpdate` | Normalización de entradas efectivas, rollouts autoregresivos y actualización capturada. Su objetivo de seguimiento con referencias no suministra exploración locomotora para WUJI. |
| TGI, `7dc5dbe0` | `tgi/src/tgi/world_model/buffer.py:ReplayBuffer.sample_windows/sample_starts` | Ventanas y memorias consistentes con episodios; el archivo persistente añade semillas, splits y estado de controlador WUJI. |
| TGI | `tgi/src/tgi/training/collector.py:Collector` | Simulación separada de aprendizaje, copias de política y streams para overlap. No se activó overlap sin comprobar su ordenamiento. |
| TGI | `tgi/src/tgi/training/trainer.py:Trainer._compile/wm_update/policy_update` | Loss multistep y fuerzas; el corte del retorno usa bootstrap en touchdowns sin apoyo. No equivale a eliminar todos los gradientes de contacto. |
| TGI | `tgi_anymal/src/tgi_anymal/world_model/networks.py:ImpulseWorldModel.step_full` | Dinámica libre más mapa aprendido de `J^T F`; fuerza normal no negativa, puerta por distancia y cono de fricción. Es una variante futura que requiere labels fiables de fuerza en todos los cuerpos. |
| DMO, `f60a9ddb` | `algorithms/dmo_shac.py:DMOShac.compute_actor_loss`, `models/dyn_model.py:GradientSwapingFunction` | Valor del forward físico y derivada del modelo. Corrige error de trayectoria, pero no corrige automáticamente un Jacobiano aprendido incorrecto. No se copió código con licencia NVIDIA al núcleo MIT. |
| SHAC, `a4c0dd16` | `algorithms/shac.py:SHAC.compute_actor_loss/compute_target_values` | Horizonte corto y bootstrap; exige fidelidad del critic y de las derivadas. |
| AHAC, `bb59db5c` | `src/shac/algorithms/ahac.py:compute_actor_loss` | Truncamiento ligado a contacto/rigidez. Sus umbrales no se transfieren a las fuerzas y escalas de WUJI. |
| PWM, `98162520` | `src/pwm/algorithms/pwm.py:compute_wm_loss/compute_actor_loss` | Supervisión temporal y optimización a través de un WM. No se importan el encoder latente, entornos DFlex ni dependencias TD-MPC2. |
| mjlab, `379c55e8` | `src/mjlab/sim/sim.py:Simulation.create_graph/step/forward` | Ya captura la simulación en CUDA Graphs. Las allocations referenciadas por un graph deben conservar su dirección. |

Fuentes científicas consultadas: [TGI](https://arxiv.org/html/2611.41771v1),
[DMO](https://machines-in-motion.github.io/DMO/),
[SHAC](https://cdfg.csail.mit.edu/assets/files/shac_iclr_2022.pdf),
[AHAC](https://proceedings.mlr.press/v235/georgiev24a.html),
[PWM](https://arxiv.org/abs/2407.02466),
[Fingers as Legs](https://arxiv.org/html/2609.17172v1),
[excitación persistente y motor babbling](https://i-rim.it/wp-content/uploads/2020/12/I-RIM_2020_paper_124.pdf).
No se identificó una implementación oficial descargable de Fingers as Legs en
los enlaces examinados; no se sustituyó por una implementación de terceros.

TGI aprende sin referencias. Sus consultas geométricas son pertinentes; sus
heightmaps, percepción y foothold predictor no son necesarios para nuestro plano.
Su regularización especular tampoco corresponde a una mano asimétrica. Su término
likelihood-ratio complementa acciones posteriores al corte; introducirlo ahora
mezclaría otro estimador con un problema de fidelidad física aún sin resolver.

## Control y representación

La acción incrementa el target: `target += 0.06*tanh(action)`; después actúan
saturación articular, cola de retardo y filtro de 3 Hz. Por ello, ruido correlacionado
en acciones puede generar deriva persistente de targets. El nuevo explorador
genera offsets acotados y transforma su diferencia al espacio de acciones mediante
la inversa de ese mismo controlador. Nunca escribe directamente `data.ctrl` para
producir una experiencia de entrenamiento.

El probe anterior `probe_morphology.py` sí cambia targets directamente, usa IK y
exige que los otros cuatro apoyos sigan cargados. Sigue siendo un diagnóstico
aislado; no se convierte en datos del controlador ni en demostración.
`build-experience` histórico usa el controlador normal, pero perturba directamente
la configuración inicial y guarda sólo parte del estado extendido.

La velocidad angular del free joint de MuJoCo está en el marco del cuerpo; la
velocidad lineal está en mundo. Las operaciones quaternion/FK conservan esa
convención. El test de retardo verifica explícitamente que la primera acción no
puede cambiar la velocidad física inmediata cuando hay retardo, aunque sí modifica
target/cola. Un gradiente de recompensa no nulo en ese paso puede provenir sólo de
regularización de acción y no acredita un gradiente de locomoción.

Se parametrizó el `dt` de la recompensa diferenciable y se corrigió su tratamiento
de `recovery` para coincidir con CPU. El integrador usa el coeficiente de subpasos
correspondiente a la decimación configurada. Se validan intervalos de tiempo,
retardo, historial y límites de acción. La configuración original de 20 ms/5 ms
mantiene el coeficiente 0,625 y la arquitectura del checkpoint.

`DifferentiableCollisionGeometry` calcula gaps al plano y normales para los 26
meshes de colisión de la mano, incluidas falanges y palma. Se contrastaron contra
vértices transformados por MuJoCo: error máximo observado 4,4e-9 m. La selección
del vértice más bajo es sólo diferenciable por partes. Esta consulta queda como
diagnóstico; no se cambiaron simultáneamente las entradas del WM ni la recompensa.

## Experiencias y exploración

`MotorExplorer` asigna entornos a articulación, dedo, par, grupo o toda la mano,
con multisine, pulsos suaves, rampas o ruido correlacionado. Cambia asignaciones
al terminar episodios. No fija apoyos ni orden locomotor; pulgar y meñique también
se excitan. Con 100 entornos se cubren las 20 articulaciones en el grupo individual.
Se persiste también el RNG y la memoria de la exploración para reanudarla.

Piloto CPU `motor_cpu_v1`: 25.600 transiciones, 100 semillas raíz, 5,12 s por entorno,
offsets entre 0,015 y 0,12 rad, sin cambios de la física. Splits 83/7/10 grupos
train/validación/test. Cero caídas y cero contactos prohibidos; las excitaciones
de grupos/globales alcanzan 31/32 patrones binarios de carga, frente a 17 del
grupo individual. Estos patrones usan el umbral 0,15 N y no certifican estabilidad.
El conjunto de test no se utilizó para ajustar el modelo.

Comparación con OU, rho=0,94 y sigma=0,12, mismo comando, semillas y presupuesto:
25.600 transiciones, 119 terminaciones físicas y 680 transiciones con contactos
prohibidos. Las amplitudes efectivas no están igualadas; no permite atribuir toda
la diferencia al tipo de señal. Es una fuente complementaria de fallos y límites
de viabilidad, no datos que deban descartarse.

El archivo persistente incluye pre/post qpos, qvel, warm-start, ctrl, reloj,
historial completo, target, filtro, cola, acción previa, fase/EMA/contacto recordado,
paso, parámetros físicos, acciones, recompensa, terminación y truncamiento por
separado, estrategia, semilla raíz, episodio, split, fuerzas por geom, velocidad de
deslizamiento, COM, velocidad de COM y momento externo de contacto.

Las fuerzas son muestras al final de cada control step, **no impulsos integrados
en subpasos**. No se usa un polígono de soporte como requisito universal.
Los bloques NPZ se escriben fuera del stepping, con cola acotada y manifest atómico
con checksums. Se validan continuidad, episodios, finitud y separación de semillas.
El lector cachea sólo estados/acciones necesarios con presupuesto de memoria.
Las ventanas que cruzan un bloque se conservan en disco pero no se muestrean en
esta versión. La mezcla histórico/reciente tiene una fracción explícita; su ajuste
adaptativo todavía no está validado.

32 transiciones CPU restauradas: error máximo de estado 0 y de recompensa
7,4e-10. Una prueba adicional cubre episodios truncados y corrupción de bloques.
El dataset se conserva en `/results/experience/motor_cpu_v1` del volumen existente
y en el [dataset privado de Hugging Face](https://huggingface.co/datasets/mbrq13/wuji-hand-dwm-physical-experience),
versión `v1/motor_cpu_v1-d5a69850f1a8`, revisión
`4e5a6079583579a2d4538d47c3feb404579e3d60`. La descarga pasó verificación de integridad.
No se guardan tokens en código, manifiestos ni logs.

## Modelo y derivadas

Se ajustó una copia del único WM residual preentrenado durante 300 actualizaciones
offline, batch 128 y horizonte autoregresivo 4, lr=5e-5. El checkpoint original se
preserva. No se entrenó un ensemble ni se mezclaron arquitecturas.

| Horizonte | Error velocidad base antes | Después | Persistencia |
|---:|---:|---:|---:|
| 1 | 0,00861 m/s | 0,00652 m/s | 0,00491 m/s |
| 4 | 0,11023 m/s | 0,01140 m/s | 0,00803 m/s |
| 8 | 0,18360 m/s | 0,01788 m/s | 0,01384 m/s |
| 16 | 0,23687 m/s | 0,02593 m/s | 0,01439 m/s |

Aunque mejora la predicción multistep, la persistencia sigue siendo mejor en esta
distribución de movimientos pequeños. Esto impide presentar el ajuste como una
validación del gradiente o como una mejora de locomoción. Esta rama motor-only
tampoco mantiene por sí sola la cobertura de fallos del dataset anterior.

`gradient_audit.audit` contrasta la primera acción de secuencias físicas desde
snapshots completos, con epsilons 0,001/0,01/0,05, direcciones del retorno del WM,
aleatorias y de articulación individual. Se separan stable/liftoff/touchdown/
contactos prohibidos/caída. Se registra si ambos lados de la diferencia finita
conservan el modo de contacto. No se interpreta una discontinuidad como un
Jacobiano suave fiable. Los reportes originales y la comparación emparejada se
conservan separados.

## Modal y rendimiento

Se reutilizan exclusivamente `wuji-hand-dwm`, `check`, `check_artifacts`,
`preflight`, `train` y `dwm-emb1-evaluation`, montado en `/results`. No se crearon
aplicaciones ni volúmenes. La imagen conserva sus versiones fijadas por `uv.lock`.
Se separó la instalación de dependencias del montaje de fuentes para reutilizar
ese layer entre revisiones. `__pycache__` no se incorpora a la imagen.

Se eliminó el rechazo artificial de runtimes >1650 s. La función `train` admite
24 h de Modal, dejando al runtime de entrenamiento un margen de 600 s para
checkpoint/evaluación/commit. La ejecución debe renovar invocaciones desde sus
checkpoints para superar ese límite técnico. Los perfiles históricos de 30 min
se mantienen para reproducibilidad, no se interpretan como límite del usuario.

Benchmark H100 80 GB, CUDA Graphs físicos activos, replay 128 pasos por entorno,
WM batch 1024/H4, actor batch 512/H16:

| Entornos | Física/s | Recolección/s | WM update | Actor update | Memoria dispositivo |
|---:|---:|---:|---:|---:|---:|
| 2048 | 97.068 | 74.927 | 0,326 s | 1,496 s | 5,54 GB |
| 4096 | 121.651 | 90.715 | 0,352 s | 1,599 s | 9,30 GB |
| 8192 | 138.892 | 101.163 | 0,354 s | 1,595 s | 16,66 GB |
| 16384 | 148.207 | 106.521 | 0,351 s | 1,605 s | 31,39 GB |

La compilación inicial de kernels se mide aparte. Son muestras cortas y una sola
configuración de batches/horizontes, no una medición de aprendizaje por hora.
El nvidia-smi de 35–39% es una muestra puntual, no utilización media. El coste del
actor domina esta configuración; duplicar entornos 8192→16384 sólo mejora ~5% el
throughput de recolección. No justifica por sí solo escoger 16384 para aprender.

## Corrección crítica de contactos Warp

La verificación del primer piloto H100 (12.800 transiciones) falló: error máximo
del estado extendido 2,71126 y de recompensa 5,66e-5. Ese dataset **no se habilita
para aprendizaje ni se sube a Hugging Face**.

Se reprodujo un defecto del lector de contactos: filtraba dim/dist/world pero no
el índice contra `data.nacon`. Warp conserva slots antiguos fuera del rango activo.
En ocho entornos y 128 pasos se observaron hasta 21 slots obsoletos con valores
plausibles. Una prueba que inyecta un slot fuera de rango reprodujo una diferencia
de fuerza de 1,06279 N. Se corrige tanto el estado/recompensa del entorno como el
diagnóstico de fuerzas. Los detalles del nuevo piloto y sus comprobaciones se
recogen en el volumen existente. El piloto corregido generó 12.800 transiciones
y redujo el error máximo de restauración a 4,59e-6 en estado y 1,12e-8 en
recompensa. Se archivó en la revisión privada `b7ab77fe3d46203757cc34d0aa877d5cd2c8d54a`
de Hugging Face, con integridad verificada tras descargarlo. La comparación
CPU–GPU coincidió en 239 de 240 observaciones de contacto geométrico. Un
touchdown distinto produjo hasta 0,00875 m/s de diferencia en velocidad lineal.
Los otros 47 estados coincidieron en modo de contacto y quedaron por debajo de
5,18e-7 m/s de diferencia. La prueba global de tolerancias quedó marcada como
fallida. La restauración dentro de Warp es una medición independiente.

## Decisiones y trabajo que sigue abierto

Se retiró el requisito >=3 dedos cargados al muestrear inicios del actor: combina
estados sin contactos prohibidos con una fracción general para conservar cambios
dinámicos y fallos. El warmup exige interacciones globales y segundos por entorno;
el horizonte de supervisión también debe caber en los datos antes de actualizar.
Los modos DWM/WM de Warp pueden usar replay y recolección tensoriales, como DMO.

La selección física favorece cualquier episodio completo y legal frente a uno
inválido. La evaluación final usa comando 0,05 m/s, 20 s, sin ruido, desde la
postura existente y con semillas distintas de selección. El conjunto de prueba
no se usa para escoger el checkpoint. Se cuentan por separado recolección, DMO,
evaluación, comprobación de actualizaciones y transiciones imaginadas.

El probe de política vectorizado ya compara políticas anterior/candidata desde
estados equivalentes y revierte actor y Adam si empeoran retorno o contactos. No
equivale a certificar gradientes del critic, y no justifica aún aumentar horizontes.

Quedan pendientes una mezcla histórica equilibrada con fallos, evaluación del
critic por perturbaciones físicas, exploración activa basada en error/gradientes,
variantes de impulso/fricción y cortes adaptativos con ablaciones. Tampoco están
completadas la comparación DWM/DMO bajo presupuesto equivalente ni la validación
reproducible de locomoción. No se cambia la recompensa para ocultar esos problemas.

## Optimización y comprobaciones posteriores

El piloto híbrido `20261212T173010Z_d6f2ada3` completó 256 iteraciones. Aceptó 8 de
24 comprobaciones cortas. Su mejor checkpoint recorrió 1,90 mm en CPU y completó
20 s sin contactos prohibidos. El final recorrió 3,37 cm en CPU con 914 pasos de
contacto prohibido y 3,29 cm en Warp con 909. Durante las iteraciones con actor,
las medianas fueron 0,196 s para recolección, 1,348 s para aprender el modelo y
1,224 s para el paso de política. El backward del actor consumió 0,686 s.

La continuación `20261212T200211Z_e94ad961` partió del mejor checkpoint del
piloto y verificó cada candidato mediante el episodio CPU nominal de 20 s. El
criterio exigía mantener o mejorar el retorno descontado sin incrementar caídas
ni contactos prohibidos. Aceptó 2 de 40 propuestas. La reutilización del resultado
del actor anterior evitó 39 rollouts CPU. La mediana de verificación fue 1,069 s.

El actor final avanzó **6,20 cm en CPU y 6,17–6,19 cm en Warp** en 20 s, con cero
caídas y cero contactos prohibidos. Una comprobación CPU registró cero contactos
prohibidos también en los 4.000 subpasos del integrador. La mayor transferencia de
apoyos ocurrió cerca del segundo 15, seguida por una meseta. El meñique soportó
carga el 99,7 % de los pasos y el medio el 79,3 %. El resultado está por debajo de
0,8 m y no demuestra una marcha sostenida. Las réplicas CPU son deterministas con
esta configuración. Las semillas adicionales no añaden diversidad física.

La cinemática diferenciable agrupa las cinco cadenas de los dedos por profundidad
y calcula los gaps de malla en lote. Mantiene la ruta serial para contrastar
resultados. Una prueba compara valores y derivadas de tips y gaps respecto a las
articulaciones, posición y cuaternión en precisión doble. En H100, con batch 512,
WM H4, DMO H8 y tres ensayos pareados tras el calentamiento:

| Operación | Serial | Agrupada | Aceleración |
|---|---:|---:|---:|
| Ajuste del modelo | 270 ms | 76 ms | 3,55× |
| Actualización DMO | 675 ms | 279 ms | 2,42× |
| Backward de DMO | 363 ms | 117 ms | 3,11× |

Las medianas de pérdida del modelo coinciden. La pérdida del actor varió cerca
de 1,1e-4 en el benchmark. Los tiempos excluyen compilación de Warp, recolección
masiva, verificación de episodios y commits de almacenamiento. La H100 conservó
CUDA Graphs para la simulación.

Los checkpoints de evaluación de esa continuación ocupan 26,4 MB cada uno,
frente a 3,56 GB en el piloto inicial. `checkpoint.pt` conserva el replay para
reanudar. Al cargarlo, se copian los tensores en la reserva existente sin mantener
otra copia completa en el dispositivo. Los checkpoints anteriores con replay
siguen utilizables si coinciden los datos de física y contacto.

La selección por distancia usa el mismo episodio CPU y sólo acepta candidatos
que aumenten la distancia proyectada y completen la prueba sin caídas ni contacto
prohibido. No reemplaza el gradiente DMO por un gradiente de la distancia medida.
El experimento `20261212T200719Z_7b1ec7e3` partió del mismo checkpoint de 1,90 mm y
rechazó sus 16 propuestas. En ese intervalo, las actualizaciones tampoco
progresaron con el criterio de retorno. Este resultado no compara ambos criterios
a lo largo de las 40 propuestas del experimento anterior.

La continuación `20261212T201251Z_45cb581b` partió de la política de 6,20 cm.
Aceptó 3 de 32 propuestas y rechazó 15 con contactos prohibidos. El mejor
checkpoint recorrió **7,15 cm en MuJoCo CPU**, con 20 s completos, cero caídas
y cero pasos de contacto prohibido. La evaluación final Warp recorrió
7,14–7,16 cm en las mismas condiciones. La velocidad proyectada CPU fue
0,00357 m/s. La auditoría CPU confirmó cero contactos prohibidos en los 4.000
subpasos y midió 4,76 de los 7,15 cm en los primeros 5 s. Como las réplicas CPU son deterministas, el resultado no mide
robustez a perturbaciones ni demuestra la meta de 0,8 m.

Con la cinemática agrupada, esta continuación empleó una mediana de 0,244 s por
bloque de ajustes del modelo y 0,139 s en el backward del actor. Comparar estos
tiempos con el piloto inicial sólo da una referencia operacional porque cambian
los estados muestreados. El benchmark de arriba aísla el cambio de cinemática.
La verificación física tomó 1,031 s de los 1,356 s de la mediana del paso de
política. La caché evitó 31 repeticiones del rollout de referencia.

Una invocación desde el volumen y su primer reintento usaron un contenedor
anterior al cambio de carga de configuraciones. Tras renovar los contenedores de
la aplicación existente, se ejecutó la configuración incluida en el deployment.
La ejecución final quedó registrada en el volumen con replay, métricas y los
checkpoints de evaluación compactos.
