# Evidencia, linaje y coste de los experimentos

[Informe principal](CRAWL_DWM.md) · [CSV de registros](assets/crawl_dwm/inventory.csv) · [Generador](../scripts/crawl_inventory.py).

El 14 de diciembre se consultó en lectura el volumen Modal `dwm-emb1-evaluation`. Se conservaron localmente [índice](../outputs/review_20261214/index.json), configuraciones, JSON de evaluación, 221 informes en directorios de auditoría, métricas y diagnósticos en `outputs/review_20261214` (ignorado por Git). No se descargaron todos los pesos ni se ejecutaron checkpoints no verificados. Los tres tar.gz locales contienen árboles de análisis de crawl y refinamiento ya disponibles. No se extrajeron sobre el trabajo existente. El inventario incluye las carpetas locales de runs, pilotos, CPU, comparación y benchmark, las ocho ejecuciones fechadas de Modal, campañas, escalado y copias de logs en investigación. Son 122 registros, 99 hashes de contenido. No son 99 ensayos independientes. Hay prefijos de ejecuciones, reintentos y ramas con contador de origen compartido. El CSV conserva el último contador disponible, campos vacíos si faltan y el primer episodio de la última evaluación encontrada. El SHA corresponde al log íntegro. Una fila no sustituye la curva.

Para refrescar la copia con credenciales de lectura usar `.venv/bin/python cloud/fetch_crawl_records.py outputs/review_nueva` y pasar esa carpeta como segunda raíz a `scripts/crawl_inventory.py`. El destino debe ser nuevo. El volumen puede cambiar. Conservar los hashes de cada corte.

## PPO y crawl

En [PPO original](../outputs/ppo_locomotion/cpu/best/report.json), 82,95 cm en 20 s y pitch 24,56°, cero aterrizajes cargados del pulgar, apoyo dorsal de medio y anular. Final 82,04 cm. Los refinamientos desde el actor 3999, F30 y F60, consumieron 49 152 000 controles de colección cada uno. Finales 76,59 y 75,61 cm, pitch 23,84° y 23,73°, tiempo cargado del pulgar 1,7 y 1,6 %, cero aterrizajes. Cambiar pesos después de consolidar esa estrategia no prueba el efecto desde cero.

En [Crawl Base original](AUDITORIA_CRAWL_43.md) el 999 dio 45,11 cm y pitch 4,86°, el 1000 dio 45,61 cm y el 3623 cayó a 6,59 cm de avance. Control quieto con yaw activo vale 25,576, superior a 24,004 y 24,436 para 999 y 3623 con pesos finales. En cambio el final mejora el retorno de 14/16 pares aleatorizados. No se deduce que el reposo sea el óptimo global. A 0,05 m/s el máximo margen planar sobre reposo es apenas 4,42 en 20 s, frente a 10 de yaw que se pueden perder al girar. El cambio de normalizador también altera el comportamiento. En el primer lote de Nueva Base, KL latente 0,01231 y posterior a normalización 0,11517. Hay que aislar esa deriva de la actualización y del ruido de simulación.

Relectura de `outputs/crawl/crawl-43-yaw-pilot-{base,y0}/eval_{cpu_best,final}/report.json`. Evaluación común, semilla 34043. Un episodio fijo más 16 aleatorios por actor. Los valores del informe de selección pueden diferir de la reevaluación. Por ejemplo, 81,19 cm en el primer episodio de selección y 81,63 en el informe común.

| Política | Recto sobre rumbo inicial, cm | Velocidad en V recto, cm/s | Velocidad aleatoria, cm/s | Cinco dedos cargados, aleatorio | Subpasos prohibidos aleatorios |
|---|---:|---:|---:|---:|---:|
| Nueva Base 2099 | 81,63 | 4,14 | 8,58 | 2/16 | 0 |
| Nueva Base 2999 | 65,69 | 3,26 | 8,83 | 1/16 | 0 |
| Y0 299 | 14,28 | 5,17 | 9,20 | 0/16 | 2 |
| Y0 2742 | −4,04 | 4,12 | 9,93 | 0/16 | 65 |

Ninguna caída. Ninguno de los cuatro satisface cinco dedos en recto. Los 65 subpasos se concentran en tres episodios (6, 1 y 58). No confundir contacto prohibido de falange con tilt de punta. Las configuraciones de los dos pilotos sólo difieren en el peso de yaw. La Base anterior comparte hiperparámetros salvo el máximo de iteraciones, pero tiene otro digest de fuentes. Las métricas difieren desde la primera actualización incluso entre Base e Y0 antes de activar yaw. No atribuir la variación a una sola causa. Y0 terminó por tiempo en 2743 actualizaciones frente a 3000. Repetir a igual presupuesto y comparar también a 2743.

En reposo nominal sin módulo, eliminar en el cálculo los contactos del pulgar cambia el margen del CoM de +40,30 a −0,15 mm, con módulo a −2,11 mm. Sin el medio permanece +40,30 mm en base. Es un análisis estático limitado por fricción y resolución. El 999 tiene 95/176/0/87/47 descargas completas, pero sólo 1/0/0/42/42 sobreviven a exigir vuelo, ascenso y traslación. Faltan impulsos y análisis dinámico para inferir propulsión causal.

## Anatomía del fallo DWM/DMO

**Primeras pruebas.** Los smokes CPU del 4 de diciembre en `outputs/runs` suelen acabar entre 14 y 57 controles. El avance de caída no es locomoción. Las tres ejecuciones remotas DWM con H4 de modelo y H8 de actor terminaron su última evaluación periódica en 38, 36 y 33 pasos, +2,12, −3,38 y −4,94 cm. El segundo log contiene 190 filas para 185 iteraciones distintas. En 32768 ejemplos de replay del tercero, error de velocidad lineal 104,4 frente a 53,3 mm/s por persistencia. La comprobación de alineación dio error cero en 31852 pares. Sobreajustar 64 ejemplos a 300 pasos dio error de entrenamiento/validación 5,68/185,55 mm/s con la pérdida original y 23,66/115,62 normalizada. Mejorar el ajuste interno podía empeorar generalización.

**Identificación.** En [ablaciones locales](../outputs/local_ablation), los pilotos inicial y 4k dieron 447,65 y 112,77 mm/s de validación al último ajuste. Curva v3 de 4/16/32/64 mil transiciones, 122,68/85,22/77,66/71,10 mm/s. En la comparación corregida sin/con gaps geométricos el error H1 pasó de 132,76 a 128,47 mm/s, H8 de 589,24 a 566,43 y H32 de 1274,47 a 1365,93. El efecto cambia de signo. Las versiones no comparten necesariamente distribución, escalas ni inicialización.

Jacobianos de **velocidad respecto al objetivo filtrado**, medidos alterando el extremo de FIFO por ε/α. Coseno medio a ε=0,001 rad, ocho ventanas por grupo. Cada pareja indica cambio de contacto / sin cambio. Los pesos son los de la pérdida de Jacobiano direccional, escala 0,05 m/s/rad.

| Ajuste | H1 | H2 | H4 | Error validación mm/s |
|---|---|---|---|---:|
| v3 4k | ,110/,100 | −,002/,076 | ,009/,045 | 122,68 |
| v3 16k | ,168/,225 | ,109/,165 | ,103/,160 | 85,22 |
| v3 32k | ,204/,251 | ,140/,235 | ,134/,285 | 77,66 |
| v3 64k | ,231/,326 | ,144/,288 | ,118/,271 | 71,10 |
| λ=0 | ,264/,398 | ,191/,312 | ,167/,288 | 66,94 |
| λ=0,03 | ,278/,398 | ,160/,359 | ,139/,227 | 67,51 |
| λ=0,1 | ,304/,419 | ,185/,421 | ,165/,297 | 66,09 |
| λ=0,3 | ,316/,461 | ,214/,501 | ,184/,396 | 65,18 |

512 etiquetas estables de 520 intentos, cuatro discontinuas y cuatro inestables sin cambio detectado. Incluso el mejor peso favorece más a los contactos estables. En el código histórico la firma `contact.start:other_contact.stop > 0.5` también binariza las cinco fuerzas a 0,5 N. No equivale al modo geométrico ni al umbral de carga de 0,15 N. Separarlos en adelante.

**DMO.** En CPU manual H4 el último episodio periódico avanza 7,08 cm con 359 controles prohibidos. En H100 el 7 de diciembre H16, modelo preentrenado y etiquetas, finales aleatorios 13,9–14,2 cm y 892–952 controles prohibidos. Repetición nominal 14,25 cm con 886/1000, apoyando falanges índice y medio. El forward físico evita deriva de estado en esa trayectoria, pero usa el Jacobiano del DWM al retropropagar y no corrige ni soporte erróneo ni recompensa explotable.

**Exploración.** MotorExplorer excita articulaciones, dedos, pares y grupos con pulsos, multisenos, rampas y ruido. En 25600 controles CPU cubre 31/32 máscaras en grupos/global y 17 en individual sin caídas ni contactos prohibidos. OU a igual N da 119 terminaciones y 680 controles prohibidos, con amplitudes distintas. Una máscara no indica frecuencia ni utilidad de transición. Ajuste motor H4 reduce el error H8 de 183,60 a 17,88 mm/s, aún peor que persistencia 13,84. En el primer piloto Warp había slots antiguos más allá de nacon. Se descartaron 12800 controles y se repitieron otros 12800. Error de restauración corregido 4,59·10⁻⁶, una divergencia de contacto en 240 comparaciones. Véase [auditoría técnica](RESEARCH_AUDIT_20261212.md).

**Selección.** En el piloto híbrido H8 del 12 de diciembre, 8/24 verificaciones cortas aceptadas, mejor válido 1,9 mm, final CPU 3,37 cm con 914 controles prohibidos. La rama de retorno de episodio completo aceptó 2/40 y alcanzó 6,20 cm. La de distancia partiendo del mismo origen aceptó 0/16. La continuación desde 6,20 cm aceptó 3/32 y alcanzó 7,1484 cm, de ellos 4,76 cm en cinco segundos. Las validaciones balanced y checkpoint aceptaron 7/31 y 3/18 según sus logs. En la compilada 166 aceptaciones y 739 rechazos Warp, 53 rollbacks y cero promociones CPU. El actor y normalizador son idénticos en 136 y 384. En 1041 CPU, 5,804 cm con 83 controles y 328 subpasos prohibidos. El archivo final de auditoría prevalece sobre el marcador pendiente. La diferencia de score entre validación corta y larga indica selección optimista.

**Gradientes de retorno respecto a la primera acción.** [Auditoría por checkpoint y horizonte](RESEARCH_PAPER_AUDIT_20261212.md) con snapshots completos, perturbaciones de 0,001/0,01/0,05 y selección de coordenadas comparables. H1 da coseno 1 por costes directos. El Jacobiano de velocidad es cero debido al retardo.

| H | Coseno mediano de retorno 136 / 384 / 1041 | Coseno Jacobiano velocidad 1041 | Coordenadas comparables |
|---|---|---:|---:|
| 4 | −0,020 / −0,067 / 0,034 | 0,347 | 233/240 |
| 8 | 0,277 / 0,338 / 0,381 | 0,252 | 198/240 |
| 16 | 0,295 / 0,226 / 0,370 | 0,148 | 155/240 |
| 32 | 0,341 / −0,158 / 0,118 | 0,276 | 52/160 |

En 1041 H8, el signo coincide 62,8 %, cociente de normas 1,49, concordancia entre dos ε físicos 0,9998 en el subconjunto estable. H32 amplifica la norma 5,16× y pierde la mayoría de las coordenadas. Los errores finales H8 en mm/s para 136/384/1041/persistencia son 13,34/8,44/8,50/9,08 en motor Warp y 211,86/88,83/68,14/51,62 en CPU correlacionado. La mejor razón predictiva agregada fue 1,165 en 1041. La proporción de mejoras físicas preservando modo fue 45,5/38,6/40,9 %. El mejor de los tres para esa regla, 136, tampoco llega a la mitad.

Con el crítico común, norma bootstrap/retorno 1,68 y coseno −0,114 en H8. Mejoraron 8/12 direcciones sin terminal y 6/12 con él. En parámetros de actor con críticos nuevos, razones 104 y 56 en paso pequeño y replay estratificado. No mezclar esas razones con las de acción. Para 1041 H8, progreso y tracking aportan normas medianas 0,01461 y 0,01161 frente a 0,00023 de footprint y 0,00022 de lift. El control optimiza un fragmento de ciclo y ve muy poco del beneficio posterior. Las discrepancias de escala, distribución, criterio y horizonte explican por qué corregir únicamente el contacto sería insuficiente.

Los 15 ensayos CPU históricos incluyen base 43–45, F60, D0, quitar extras, H16, quitar bootstrap, excitación de política, un ajuste WM, replay estratificado, paso pequeño 43–45 y PPO. Salvo PPO arrancaron desde 136. Semilla 43, base final 4,06 cm con caída, H16 −3,09 cm con caída y sin bootstrap −2,31 cm con 785 controles prohibidos. Con paso diez veces menor los mejores cambios fueron +0,779/+1,162/−0,720 mm. Ninguna evidencia de aprendizaje robusto desde cero.

## Libro de interacciones

Unidad física = un control efectivamente simulado por entorno, incluidos los carriles que Warp sigue ejecutando. Cada control estándar tiene cuatro subpasos. No duplicar la evaluación final que hereda el siguiente segmento. Para las ramas se restan los contadores del padre en 64, 104 o 136. E incluye inicial y final separadas si constan. A cuenta los episodios de auditoría Modal además del verificador interno V. Guion indica ausencia de contador separado.

| Ejecución | Colección | Forward DMO | V | E | A | Imaginadas de actor |
|---|---:|---:|---:|---:|---:|---:|
| ff2fe572 | 2048 | — | — | 330 | — | 6656 |
| f9c48a86 | 284160 | — | — | 1578 | — | 187392 |
| bbaeeab5 | 1182528 | — | — | 10594 | — | 786432 |
| b35af7c5 CPU manual | 14336 | 3488 | — | 29006 | — | 0 |
| 23ec2403 | 1429504 | 4866048 | — | 21369 | — | 0 |
| d6f2ada3 | 4194304 | 790528 | 786432 | 15417 | — | 0 |
| e94ad961 | 655360 | 163840 | 40840 | 3000 | — | 0 |
| 7b1ec7e3 | 262144 | 65536 | 16813 | 3000 | — | 0 |
| 45cb581b | 524288 | 131072 | 33000 | 6000 | — | 0 |
| balanced | 2031616 | 253952 | 124992 | 0 | 12000 | 0 |
| checkpoint | 294912 | 73728 | 41472 | 0 | 12000 | 0 |
| compiled | 29655040 | 14827520 | 2085120 | 32709 | 139383 | 0 |
| PPO original | 408059904 | — | — | 253062 | 129000 | 0 |
| Cada refinamiento PPO | 49152000 | — | — | 33000 | 18000 | 0 |
| Crawl original | 356253696 | — | — | 222000 | 114000 | 0 |
| Nueva Base | 294912000 | — | — | 182091 | 93000 | 0 |
| Y0 | 269647872 | — | — | 168000 | 90000 | 0 |

Partidas adicionales identificables, sin sumar copias. Los ocho informes de jacobianos implican 8×16×(1+2+4)×(1+2×20×3)=108416 controles según el bucle de [diferencias](../scripts/check_control_gradients.py). Generar una vez las 520 sondas de etiquetas implica 2600. Las acciones FD v1, emparejada previa y posterior declaran 10044+9720+9720. Los 15 ensayos CPU suman 48000 de colección, 217050 de evaluación y 96000 imaginadas. Auditoría de checkpoints 235560, términos 6336, restauración 24, reevaluaciones 6000 y gate H100 1592. Los cuatro informes comunes de Nueva Base/Y0 añaden 68000 controles. Separar además datasets, comprobaciones de paridad, calibraciones y benchmarks de infraestructura. Siempre contabilizar trabajo descartado.

La campaña compilada sola identifica **46739772** nuevos controles físicos. El tiempo efectivo de 3369,77 s se reparte en 68,25 colección, 231,01 WM, 852,62 actor, 65,77 evaluación y 2152,11 sin desglose. 0,269 propuestas/s y 62,3 % GPU frente a 1,264 y 84,3 % en benchmark. Hasta 350 GiB potenciales de serialización de rollback, sin medición de tráfico. [Escalado H100](H100_SCALING_20261212.md) y [pipeline](H100_PIPELINES.md) distinguen simulación de aprendizaje. A 4096 entornos, 21799 transiciones/s DWM frente a 192093 PPO en ese microbenchmark. No extrapolar rendimiento por muestra desde throughput. No se dispone de facturación ni hay un total histórico exacto defendible por anclas sin contador, corridas repetidas, auxiliares sin registro completo y revisión de fuentes no recuperada de la campaña compilada. Los costes anteriores son partidas identificadas, no una suma certificada.
