# WujiHand: postura nominal de garra

La postura base 302 se obtuvo buscando **posiciones de las cinco puntas en el frame nivelado de locomoción V**. El pulgar (1) y el meñique (5) quedan atrás y a los lados; índice (2), medio (3) y anular (4) quedan adelantados y separados. El meñique conserva flexión distal de 0,229 y 0,239 rad. Esta geometría es una condición inicial para DWM, sin secuencia de marcha prescrita.

## Modelo, búsqueda y filtros

El MJCF de la primera generación tiene cuatro articulaciones actuadas por dedo. En los dedos 2–5, la primera y las dos distales flexionan alrededor del eje local Y, mientras que la segunda abduce alrededor de −X. La base del pulgar está rotada y su segunda articulación emplea −Y; por eso no se reflejaron ángulos entre dedos. La cinemática inversa respetó límites de articulación, flexión positiva en las dos articulaciones distales de los dedos centrales y flexión positiva del meñique. Las puntas se midieron en los sitios de los eslabones distales; las geometrías de colisión de las almohadillas se usaron para ajustar su altura real sobre el suelo. Se descartaron autocolisiones y contactos del suelo fuera de las cinco geometrías terminales.

Se ensayaron 768 combinaciones de ocho familias de huellas, con perturbaciones de hasta 12 mm por punta, inclinación longitudinal de la palma entre −12° y +12°, inclinación lateral entre −10° y +11° y altura inicial variable. Las condiciones geométricas suaves penalizaron puntas centrales a menos de 75 mm hacia delante, menos de 25 mm de diferencia longitudinal frente a los apoyos posteriores, menos de 18 mm de separación lateral entre dedos centrales, menos de 75 mm de ancho posterior, menos de 95 mm de longitud de huella y poco margen articular. La búsqueda conservó 123 candidatas después de la estabilización de **4 s con targets fijos**: todas tienen cinco fuerzas terminales mayores de 0,12 N al terminar, fuerzas mayores de 0,08 N durante el último segundo, margen de soporte de más de 12 mm y ningún contacto prohibido. Las condiciones geométricas son penalizaciones, no ángulos copiados de la imagen.

## Tres morfologías comparadas

| Candidata | Fuerzas de las puntas 1–5 (N) | Margen con 5 puntas (mm) | Menor margen al retirar una (mm) | Longitud de huella (mm) | Inclinación de palma longitudinal/lateral | Dedos liberados y recolocados |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [528](assets/stance/candidate_528_top_labeled.png) | 1,38 / 0,52 / 0,97 / 1,10 / 0,61 | 43,0 | −8,8 | 128,5 | 0,0° / 1,9° | 1/5 |
| **[302](assets/stance/candidate_302_top_labeled.png)** | **1,23 / 0,78 / 0,81 / 1,30 / 0,47** | **30,8** | **+9,6** | **102,3** | **3,1° / 7,3°** | **5/5** |
| [564](assets/stance/candidate_564_top_labeled.png) | 1,20 / 0,87 / 0,88 / 1,07 / 0,57 | 39,0 | +6,6 | 95,7 | 2,6° / 10,0° | 4/5 |

Las figuras superiores identifican los cinco dedos, el CoM, el polígono de soporte y +Xᵥ. La candidata 528 estira más el índice, pero su CoM sale del polígono de cuatro puntas al retirar el pulgar. La 564 flexiona mucho el meñique, pero el pulgar no se liberó manteniendo las otras cuatro fuerzas. La 302 conserva el meñique flexionado y superó los cinco ensayos dinámicos; se usó como base del refinamiento local. Vistas adicionales: [528 frontal](assets/stance/candidate_528_front.png), [528 lateral](assets/stance/candidate_528_side.png), [302 frontal](assets/stance/candidate_302_front.png), [302 lateral](assets/stance/candidate_302_side.png), [564 frontal](assets/stance/candidate_564_front.png) y [564 lateral](assets/stance/candidate_564_side.png).

## Validación de la base 302

Después de integrar y recalibrar la 302, el control frame tiene yaw de −0,2527 rad. Las puntas en V (X, Y, mm) son: pulgar (4, 35), índice (85, 53), medio (88, 13), anular (74, −48) y meñique (3, −39). El CoM está cerca de (54, 4) mm respecto a la palma. El polígono de soporte mide 0,00698 m²; el margen de CoM con las cinco puntas es 30,7 mm y el peor margen con cuatro es 9,5 mm. Las fuerzas finales son 1,21 / 0,80 / 0,81 / 1,30 / 0,48 N. La postura mantuvo los cinco contactos durante 20 s de targets fijos, sin contactos prohibidos en los últimos 4 s y con 0,175 mm de deriva de raíz.

Cada dedo se ensayó individualmente con una elevación objetivo de 10 mm y seis desplazamientos pequeños de la punta en V. La prueba de éxito exigió fuerza menor de 0,05 N en el dedo liberado, más de 0,08 N en cada uno de los otros cuatro, CoM dentro del polígono restante y recolocación en una ubicación distinta con las cinco fuerzas restauradas. Los cinco dedos completaron al menos un ciclo. El índice sólo completó los desplazamientos lateral y hacia atrás en esta prueba: su segunda articulación está a 0,015 rad del límite superior. Aun así, el muestreo local sin colisiones encontró recorrido aéreo longitudinal para los dedos centrales de aproximadamente −25 a +20 mm (índice), −31 a +35 mm (medio) y −33 a +35 mm (anular), además de 11–14 mm de elevación local. Son rangos muestreados, no límites globales de workspace.

Una recolocación adelantada del anular produjo +1,9 mm de movimiento de raíz en Xᵥ; otra del pulgar produjo +7,8 mm, con componente lateral apreciable. Estas pruebas muestran transferencia de peso y respuesta de desplazamiento a ciclos breves de apoyo y propulsión, pero no demuestran marcha sostenida ni una política aprendida. El modelo simulado pesa 0,468 kg y no incluye la carga dorsal ni la calibración de actuadores del experimento de [*Fingers as Legs*](https://arxiv.org/pdf/2609.17172).

Los targets finales, la raíz estabilizada, el control frame y la huella recalibrada están en [nominal_stance.json](../configs/env/nominal_stance.json); la 302 original se conserva en [stance_refinement_seed.json](../configs/env/stance_refinement_seed.json). Las métricas completas, incluidas fuerzas, márgenes, reserva articular y muestras de workspace, están en `outputs/stance_search/nominal_validation.json` (artefacto local ignorado por Git).

```bash
uv run python scripts/prepare_assets.py
uv run python scripts/search_morphology.py --count 768
MUJOCO_GL=egl uv run python scripts/render_morphology.py 528 302 564
uv run python scripts/probe_morphology.py 528 302 564
uv run python scripts/refine_nominal_stance.py --select 10
uv run python scripts/prepare_assets.py
uv run python scripts/calibrate_stance.py
uv run python scripts/prepare_assets.py
uv run python scripts/validate_nominal_stance.py
```

## Refinamiento definitivo 302r10

Se ensayaron 36 objetivos locales de punta y abducción del índice alrededor de la 302; 23 conservaron los filtros físicos y geométricos. Los targets del pulgar, medio, anular y meñique quedaron idénticos. Los apoyos posteriores se desplazaron menos de 1,3 mm en V después de estabilizar. La [vista lateral individual de índice, medio y anular](assets/stance/central_lateral_profiles.png) traza las bases de sus eslabones y cada punta: los tres avanzan desde la palma y sus segmentos terminales vuelven hacia el interior, sin inversión de la cadena. La curvatura del índice cambió suavemente; medio y anular conservaron sus perfiles. También se generaron las vistas [frontal](assets/stance/nominal_front.png), [lateral](assets/stance/nominal_side.png) y [superior etiquetada](assets/stance/nominal_top_labeled.png) de la postura final.

| Métrica | 302 base | 302r10 definitiva |
| --- | ---: | ---: |
| Segunda articulación del índice, target / reserva al límite superior | 0,480 / 0,015 rad | **0,400 / 0,095 rad** |
| Flexión distal del índice, articulaciones 3 / 4 | 0,610 / 1,200 rad | **0,643 / 1,291 rad** |
| Fuerzas de las puntas 1–5 | 1,21 / 0,80 / 0,81 / 1,30 / 0,48 N | **1,31 / 0,58 / 1,09 / 1,23 / 0,38 N** |
| Margen de CoM con cinco contactos | 30,7 mm | **30,3 mm** |
| Peor margen de CoM con cuatro contactos | 9,5 mm | **8,6 mm** |
| Índice: liberación y recolocación hacia delante | No pasó | **Pasó** |
| Ciclos completos de liberación y recolocación | 5/5; índice sólo lateral o atrás | **5/5; índice también adelante** |
| Estabilidad con targets fijos durante 20 s | 5 contactos, 0,175 mm de deriva | **5 contactos, 0,173 mm de deriva** |

En la 302r10, los márgenes de cada subconjunto de cuatro puntas son 8,6 / 17,9 / 24,3 / 9,1 / 17,8 mm al retirar respectivamente pulgar, índice, medio, anular y meñique. Las fuerzas mínimas del último tramo de la prueba de 20 s fueron 1,28 / 0,60 / 1,08 / 1,22 / 0,40 N. No aparecieron contactos prohibidos. La punta del índice se recolocó +1,55 mm en Xᵥ en una prueba física con objetivo de elevación de 10 mm y +6 mm de avance; las cinco puntas recuperaron carga. Esto comprueba una maniobra local, no un paso completo del cuerpo.

El muestreo de workspace aéreo longitudinal en V dio intervalos de −14,6 a +21,4 mm para el pulgar, −23,1 a +23,8 mm para el índice, −29,3 a +33,6 mm para el medio, −32,9 a +37,2 mm para el anular y −26,3 a +4,5 mm para el meñique. Son muestras locales sin colisiones con perturbaciones articulares de ±0,25 rad. Las máximas elevaciones muestreadas fueron 17,6 / 13,6 / 14,2 / 13,4 / 32,7 mm. El índice conserva además 0,160 rad de margen en su primera articulación y 0,279 rad en la cuarta; la mejora de abducción no se obtuvo enderezando el dedo.

La siguiente tabla reúne la carga de contacto al inicio de la 302r10, la menor reserva respecto a cualquier límite articular de cada dedo y el desplazamiento longitudinal final de una recolocación adelantada individual. Todos esos ensayos acabaron con cinco fuerzas positivas y sin contacto prohibido.

| Dedo | Fuerza nominal (N) | Menor reserva articular (rad) | Workspace aéreo Xᵥ (mm) | Recolocación adelantada Xᵥ (mm) |
| --- | ---: | ---: | ---: | ---: |
| Pulgar | 1,31 | 0,119 | −14,6 a +21,4 | +2,62 |
| Índice | 0,58 | 0,095 | −23,1 a +23,8 | +1,55 |
| Medio | 1,09 | 0,256 | −29,3 a +33,6 | +2,52 |
| Anular | 1,23 | 0,193 | −32,9 a +37,2 | +2,13 |
| Meñique | 0,38 | 0,347 | −26,3 a +4,5 | +3,17 |

Se generaron [experiencias de entrenamiento](../outputs/experience/302r10_train.npz) y [validación separada](../outputs/experience/302r10_validation.npz) mediante acciones correlacionadas aleatorias, sin imponer una secuencia de marcha. Contienen 5.007 y 1.082 transiciones físicas válidas, respectivamente, con semillas disjuntas; los metadatos guardan la huella SHA-256 de esta postura. Los episodios con caídas se conservan como ejemplos dinámicos, no como demostraciones de locomoción. El refinamiento quedó cerrado en 302r10 tras superar los criterios establecidos.
