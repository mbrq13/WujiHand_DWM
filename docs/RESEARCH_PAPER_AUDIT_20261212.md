# Auditoría de locomoción WUJI y del DWM

**Resultado al 12 de diciembre de 2026.** El actor aprobado de la iteración 136 recorrió **0,071484 m** en 20 s en MuJoCo CPU y **0,071594 m** en Warp, sin caídas ni contactos prohibidos en los substeps auditados. La velocidad efectiva CPU fue 3,574 mm/s con comando de 50 mm/s. Una propuesta imaginada con paso reducido llegó a 0,072646 m en CPU. La mejora se observó en dos de tres semillas y la mejor propuesta apareció en la primera actualización. La meta de 0,8 m permanece abierta.

## Formulación del paper y escena WUJI

| Componente | Paper | Implementación y contraste |
|---|---|---|
| Marco de control | $q_V=q_B\otimes q_{\mathrm{off}}$. El offset nivela la postura asentada y define $X_V$ desde la palma hacia el centroide de los orígenes distales índice–meñique. | CPU, Warp y DWM usan ese offset fijo. $X_V$ es longitudinal, $Y_V$ lateral y $Z_V$ vertical en la postura nominal. El marco rota con la palma. La velocidad lineal generalizada está en mundo y la angular de la raíz en cuerpo. |
| Footprint | $-30\sum_j (p_j-p_j^*)^\top \operatorname{diag}(0.25,1,1)(p_j-p_j^*)$ con posiciones relativas a la palma. | Se guardan cinco referencias de la postura asentada. El error máximo por coordenada al reset es $4,03\times10^{-8}$ m. Los tres caminos aceptan peso y anisotropía configurables. El ensayo con peso −60 cambia solo ese peso. |
| Lift | EMA compleja de $u_j e^{-i\phi}$, $\alpha=\Delta t/(\Delta t+0.3)$, frecuencia 1–3,5 Hz según rapidez y smoothstep 0,005–0,015 m/s. | CPU y Warp estiman $u_j$ por diferencias de posiciones locales entre controles. No son la derivada instantánea $R_V^\top(v_j-v_B-\omega_B\times(p_j-p_B))$. El DWM usa la misma diferencia sobre FK y una compuerta de contacto con derivada sustituta. |
| Ciclo y direction | Lift requiere descarga bajo 0,15 N y carga previa desde el último wrap. Direction penaliza el movimiento hacia atrás en vuelo con peso −0,5. Ambos se apagan bajo 0,02 m/s de comando. | Fases, EMA y memoria reinician por episodio. El cambio de comando en el visor también los reinicia. La memoria expira al envolver la fase. Direction aplica la parte positiva del desplazamiento contrario por unidad de tiempo, sin exigir carga previa. |
| Curriculum | Lift 6,25 durante 18.000 controles por entorno y después decae geométricamente a 0,625 en 36.000 controles. Yaw pasa de 0 a 0,5 al mismo umbral inicial. | Se configura por contador de controles por entorno, con evaluación en el límite de cada control. La campaña dejó lift en 6,25 y yaw en cero. A 0,05 m/s la frecuencia es 1,536 Hz y un ciclo dura 651 ms. Horizontes 8 y 32 abarcan el 25% y el 98% de ese periodo, respectivamente. |
| Control | 20 incrementos de objetivos, $0.06\tanh(a)$ rad, límites, un control de retardo, filtro de 3 Hz, 50 Hz y cuatro substeps a 200 Hz. | La actualización del objetivo, FIFO y filtro exponencial coinciden computacionalmente en los tres caminos. Los índices de qpos, qvel y actuadores cubren pulgar–meñique en bloques de cuatro. El historial de 392 entradas se dispone por instante y se usa como en los checkpoints existentes. |
| Seguimiento y regularización | Kernels de velocidad planar y yaw con anchos 0,10 m/s y 0,225 rad/s. Penalizaciones por otros contactos, $v_z$, $\omega_{xy}$, cambio de acción, torque y aceleración articular. | Se conserva el escalado del repo por $\Delta t$. El esfuerzo físico usa fuerza generalizada y el DWM aproxima la fuerza con $K_p e$ saturado. Tilt, clearance, límites, magnitud de acción y el término acotado de progreso son extensiones locales. |
| Caídas y plataforma | Palma en suelo, roll mayor que 35° o pitch mayor que 30°. Isaac Lab con carga dorsal de 80 g y calibración de actuadores. | El preset local activa esos límites en $V$. Las configuraciones archivadas usan los límites históricos basados en las componentes de gravedad y altura mínima. La escena conservada pesa 0,468 kg y usa el MJCF local. La red PPO y el orden del historial tampoco reproducen exactamente el entrenamiento publicado. |

El preset [paper_reward_cpu.yaml](../configs/experiments/paper_reward_cpu.yaml) activa los pesos del paper, deshabilita los términos locales y usa PPO independiente. Su presupuesto corto deja el ensayo en la primera fase del curriculum. En las ablaciones publicadas, retirar footprint redujo la velocidad media en 0,79 cm/s. Doblar su peso aumentó la participación y mejoró el asentamiento del dedo con peor contacto frente a doblar lift, con diferencia de velocidad incierta. Eliminar direction aumentó la participación reportada, con beneficio de velocidad incierto. [Fingers as Legs, secciones III, IV y VI](https://arxiv.org/html/2609.17172v1).

## Contactos y geometría observados

| Actor | Avance CPU | Contactos prohibidos, controles / substeps | Carga pulgar / índice / medio / anular / meñique |
|---|---:|---:|---|
| 136 | 0,071484 m | 0 / 0 | 10,8% / 82,2% / 16,5% / 82,7% / 99,4% |
| 384 | 0,071484 m | 0 / 0 | 10,8% / 82,2% / 16,5% / 82,7% / 99,4% |
| 1041 | 0,058040 m | 83 / 328 | 8,4% / 84,7% / 14,1% / 87,4% / 99,6% |

Los tensores del actor y su normalizador son idénticos en los checkpoints 136 y 384. El DWM de 384 sí cambió. Por eso el desplazamiento registrado en Warp en la evaluación periódica 384 no representa un nuevo actor CPU. El actor 136 ganó 39,49 mm entre los segundos 2 y 4, y 1,70 mm en el último intervalo de dos segundos.

En 1041, el dedo medio se desplazó en promedio −83,7 mm en $X_V$ y +54,9 mm en $Z_V$ respecto a la referencia. Su desviación lateral RMS fue 6,0 mm. El índice tuvo desviación lateral RMS de aproximadamente 60 mm. La media lateral del dedo medio fue cercana a cero durante el episodio. El pulgar quedó subcargado y el meñique soportó una media de 2,172 N, el 48% de la fuerza normal media de las cinco puntas. El patrón aparece también en el actor válido de 136. La postura fija y los movimientos articulares manuales son compatibles con estos resultados. La evidencia no justifica retocar ejes, URDF o geometría de contacto.

La evaluación registra avance sobre el eje longitudinal horizontal inicial y velocidad efectiva como avance dividido por duración. También registra fuerzas, deslizamiento ponderado por carga, aterrizajes, duración del soporte, desviaciones y márgenes articulares. El seguimiento de velocidad del reward usa el marco que rota con la palma. La participación usa tres aterrizajes y 5% del tiempo bajo carga por dedo. El informe de tilt y asentamiento bajo 64° se activa al proveer cinco ejes distales calibrados en `pad_axes_local`. La escena actual separa la punta del resto de falanges, pero no incluye los ejes de pad firmados del paper. Los resultados históricos carecen de una clasificación validada de uña frente a pad. [Métricas de contacto del paper](https://arxiv.org/html/2609.17172v1#S6.SS1).

## Predicción, derivadas y utilidad física

Se reutilizaron las mismas 256 ventanas del split 1 por horizonte y dataset, con semilla 1729. La tabla presenta el error final euclidiano de velocidad en mm/s. Los JSON contienen además error de posición, orientación, fuerza y probabilidad de contacto, y el subconjunto de cambios de contacto.

| Dataset | H | DWM 136 | DWM 384 | DWM 1041 | Persistencia |
|---|---:|---:|---:|---:|---:|
| Motor pilot Warp | 1 | 4,597 | 4,295 | 4,546 | 3,088 |
| Motor pilot Warp | 4 | 10,217 | 7,062 | 6,321 | 7,392 |
| Motor pilot Warp | 8 | 13,344 | 8,436 | 8,495 | 9,076 |
| Motor pilot Warp | 16 | 22,639 | 12,487 | 12,958 | 12,323 |
| Motor pilot Warp | 32 | 61,044 | 22,112 | 21,181 | 14,874 |
| Correlated CPU | 1 | 35,058 | 35,059 | 38,140 | 23,210 |
| Correlated CPU | 4 | 115,164 | 68,100 | 57,591 | 35,008 |
| Correlated CPU | 8 | 211,861 | 88,825 | 68,143 | 51,615 |
| Correlated CPU | 16 | 340,048 | 115,141 | 83,645 | 80,228 |
| Correlated CPU | 32 | 369,136 | 126,177 | 103,641 | 83,424 |
| Motor CPU | 8 | 15,538 | 9,040 | 9,243 | 13,057 |
| Motor CPU | 32 | 56,584 | 19,996 | 22,622 | 17,281 |

Las auditorías CPU repitieron cada rama desde el snapshot completo, con controlador, historial, tiempo y warmstart. Se perturbó únicamente la primera acción, en las veinte coordenadas, con amplitudes 0,001, 0,01 y 0,05. La auditoría separa ventanas estables, despegues, aterrizajes, transferencias, contactos prohibidos y caídas. Las clases se pueden solapar. Para comparar derivadas se retienen perturbaciones que preservan la secuencia de contactos y el estado de terminación respecto a la rama central. Los eventos fuera de ese subconjunto quedan registrados. Se ensayó el critic congelado de 136 como referencia común, sin reutilizarlo para los ensayos de entrenamiento.

| H | Coseno mediano de retorno 136 / 384 / 1041 | Coseno mediano del Jacobiano de velocidad 1041 | Coordenadas con contacto preservado |
|---|---|---:|---:|
| 1 | 1,000 / 1,000 / 1,000 | — | 240/240 |
| 4 | −0,020 / −0,067 / 0,034 | 0,347 | 233/240 |
| 8 | 0,277 / 0,338 / 0,381 | 0,252 | 198/240 |
| 16 | 0,295 / 0,226 / 0,370 | 0,148 | 155/240 |
| 32 | 0,341 / −0,158 / 0,118 | 0,276 | 52/160 |

A un control, la derivada de velocidad respecto a la acción es cero por el retardo. El coseno de retorno mide sobre todo regularización directa. En H8 para 1041, la coincidencia mediana de signo del retorno fue 0,628, la relación de normas 1,49 y el coseno entre diferencias físicas a 0,001 y 0,01 fue 0,9998 en coordenadas comparables. La mediana de relación bootstrap/retorno en norma de gradiente de acción fue 1,68 y su alineación −0,114. Ocho de doce direcciones del retorno solo mejoraron el retorno físico con el paso de prueba, frente a seis de doce para retorno más bootstrap. A H32 hay menos direcciones comparables y la norma mediana de 1041 fue 5,16 veces la física.

La auditoría de términos de 1041 a H8 arrojó normas medianas de gradiente respecto a la primera acción de 0,01461 para progreso, 0,01161 para tracking, 0,00061 para direction, 0,00047 para tilt, 0,00023 para footprint, 0,00022 para lift y 0,00013 para otros contactos. En el rollout CPU completo de 136, las contribuciones integradas fueron +15,703 tracking, +0,600 progreso, −8,284 footprint, −3,419 tilt, −0,0286 direction y +0,00138 lift. Un término puede dominar el retorno acumulado y aportar una derivada pequeña en un horizonte corto.

El checkpoint predictivo separado corresponde a **1041**, con cociente medio error/persistencia de 1,165 frente a 1,231 de 384 y 2,439 de 136. El diferencial corresponde a **136** con la regla de mejora de retorno y contacto preservado a H4–32. Sus proporciones fueron 45,5% para 136, 38,6% para 384 y 40,9% para 1041. La selección es relativa a estos checkpoints y ventanas. El mejor actor de referencia sigue siendo el validado en CPU. No hay pesos confirmados para 768 ni 1024. Los informes de esas iteraciones se conservan como mediciones históricas.

## Protocolo y rendimiento

La selección comprobada por Warp conserva un filtro corto y exige una trayectoria completa de 20 s desde la postura inicial antes de aplicar la propuesta. El candidato se compara con el actor vigente a igual escala de evaluación. Un contacto prohibido o caída en un substep invalida la trayectoria completa. Modal realiza una auditoría CPU independiente que puede promover un actor o restaurar el aprobado con su optimizador. El registro persistente de rollback referencia snapshots livianos y se reaplica en la frontera de iteración original al recuperar un checkpoint. Los checkpoints de replay siguen en el intervalo periódico y al finalizar el segmento.

Los 905 registros de la campaña suman **29.655.040** nuevas transiciones de recolección, **14.827.520** para el forward físico de DMO, **2.085.120** para verificación Warp y **32.709** para evaluación periódica. Modal contiene 59 informes de CPU con **139.383** controles ejecutados. El total nuevo identificado es **46.739.772**. El conteo histórico no separaba las transiciones de construcción de anclas. Hubo 166 aceptaciones Warp, 739 rechazos, 53 rollbacks y ninguna promoción CPU. El informe final de Modal vive en el buzón de auditoría de 1041 con score −1249, aunque el estado del segmento conserva el marcador pendiente.

El reloj efectivo de 3.369,77 s contiene 68,25 s de recolección, 231,01 s del optimizador del DWM, 852,62 s del optimizador del actor y 65,77 s de evaluaciones. La diferencia de 2.152,11 s queda fuera de esos relojes. Las iteraciones múltiples de 16 tuvieron mediana 3,91 s frente a 1,03 s global. El código revisado serializaba el checkpoint completo durante rollback. El tamaño de 6,6 GiB multiplicado por 53 da unos 350 GiB potenciales de serialización, sin una medición separada del tráfico efectivo o del tiempo. La campaña obtuvo 0,269 propuestas/s y 62,3% de uso GPU medio muestreado frente a 1,264 propuestas/s y 84,3% del benchmark. Se instrumentaron serialización, commit de volumen, espera/gestión de auditoría, reconstrucción de anclas, compilación y las dos etapas de verificación.

El `config.json` remoto coincide byte a byte con el local. El YAML remoto coincide con la copia local y los hashes de los tres artefactos de preentrenamiento y etiquetas corresponden a la configuración efectiva. Los tres manifests locales coinciden con la revisión privada de Hugging Face `b7ab77fe3d46203757cc34d0aa877d5cd2c8d54a`. El digest registrado de código para la campaña fue `3c8b541f1f16520c901568107f9dccf802dd07d3dfd653227afa71da0d5be34f` con base `56db4b47784333b993ac25069eb4abbfc3951ead`. No se reprodujo ese digest con los árboles Git de esa base o de `eff197ab0ad19e87c4ac54c574a6895f1f0c034e`, incluso agregando el YAML de campaña. Los tiempos históricos de rollback y sincronización no se pueden atribuir exactamente al código actual.

La restauración CPU reprodujo el estado almacenado con error máximo cero en 24 transiciones del dataset. En la comprobación breve H100 hubo 0/240 desacuerdos de contacto geométrico en 48 controles emparejados, error máximo de qvel $8,92\times10^{-5}$, error de fuerza mundial máximo 0,00542 N y error de restauración Warp $1,53\times10^{-5}$. El probe capturado en CUDA Graphs y el probe eager dieron desplazamientos de probe prácticamente iguales. En el DWM compilado, los errores máximos fueron $9,54\times10^{-7}$ en la predicción y $2,50\times10^{-8}$ en el gradiente. La comprobación consumió 1.592 transiciones físicas y cero actualizaciones de parámetros.

Una segunda comprobación Warp comparó los actores 136 y 1041 durante 20 s cada uno con el código del filtro final. El actor 136 quedó válido con 0,071594 m. El actor 1041 recorrió 0,058081 m y registró 83 controles con contacto prohibido. Esta comprobación añadió 2.000 transiciones físicas y quedó identificada por el digest de fuentes `6993c87bd5a7caf1863d72f7d554ad5a938afd4806d75e7bfdd1a0e6d445e44a`.

## Ensayos locales

DMO usa el simulador para el forward de la optimización y el DWM para el backward. La campaña DMO hizo cero transiciones imaginadas. Los ensayos locales de DWM generaron el forward y el backward con el modelo. Sus transiciones físicas se usaron para recolección y evaluación.

Cada brazo imaginado hizo 100 propuestas y recolectó 3.200 transiciones. El horizonte 8 usó 6.400 transiciones imaginadas y H16 usó 12.800. La evaluación física se hizo cada 25 propuestas y al final. El total físico efectivo varió por terminación anticipada en las evaluaciones. Los 15 ensayos sumaron 48.000 transiciones de recolección, 217.050 de evaluación física y 96.000 imaginadas. Las diferencias finitas principales consumieron 235.560 transiciones CPU, el desglose adicional por término 6.336, la restauración 24 y las reevaluaciones de actores 6.000. Los ensayos inicializaron el actor aprobado y el DWM 136, con critic, optimizadores y replay nuevos. PPO se entrenó desde cero como control independiente.

| Variante, semilla 43 | Mejor nueva evaluación CPU válida | Actor final, avance | Actor final, controles prohibidos / caída |
|---|---:|---:|---|
| DWM base | 0,07007 m | 0,04061 m | 0 / sí |
| Footprint −60 | 0,07007 m | 0,04112 m | 0 / sí |
| Direction 0 | 0,07007 m | 0,04069 m | 0 / sí |
| Regularización local 0 | 0,07007 m | 0,04156 m | 0 / sí |
| Horizonte 16 | 0,06981 m | −0,03092 m | 60 / sí |
| Bootstrap 0 | — | −0,02312 m | 785 / no |
| Excitación centrada en política | 0,07007 m | −0,02076 m | 0 / sí |
| Una actualización de DWM | 0,06999 m | 0,04208 m | 0 / sí |
| Replay estratificado | 0,06971 m | 0,03846 m | 0 / sí |
| Paso de actor diez veces menor | 0,07226 m | 0,06925 m | 374 / no |
| PPO independiente | — | 0,07890 m | 217 / sí |

Con el paso reducido, las mejores propuestas válidas en semillas 43, 44 y 45 recorrieron 0,072263, 0,072646 y 0,070764 m. Los cambios respecto a la referencia fueron +0,779, +1,162 y −0,720 mm. El mejor desplazamiento fue el de la primera propuesta de la semilla 44 y se reprodujo en una auditoría CPU separada de 20 s. La mejora fue pequeña y no se repitió en las tres semillas. La retirada del bootstrap no bastó para preservar la validez física. En los ensayos instrumentados de paso reducido y replay estratificado, la mediana de la relación de normas bootstrap/retorno en parámetros del actor fue 104 y 56, con cosenos 0,070 y 0,042. Esos críticos se entrenaron desde cero y tienen un comportamiento distinto al critic archivado de la campaña. El brazo PPO de solo 3.200 transiciones tampoco establece la viabilidad del entorno a la escala del paper.

Para reproducir la comparación y los ensayos locales desde la raíz del repositorio

```sh
.venv/bin/python scripts/compare_campaign_models.py
.venv/bin/wuji-dwm audit-action-gradients outputs/runs/wuji-compiled-v1/checkpoints/initial_checkpoint.pt \
  outputs/research/correlated_cpu_v1 --output outputs/paper_audit/initial_gradient.json \
  --samples-per-group 2 --critic-checkpoint outputs/runs/wuji-compiled-v1/checkpoints/initial_checkpoint.pt
.venv/bin/python scripts/compare_campaign_models.py --select-only
.venv/bin/python scripts/run_paper_ablation.py baseline 43 --output outputs/paper_audit/reproduction
```

Las salidas están en `outputs/paper_audit/` y los artefactos originales permanecen en sus rutas. Los ensayos realizados permiten aislar fallas de selección y de gradiente. La locomoción sostenida, los ejes de pad calibrados y una reproducción del entrenamiento de Isaac Lab siguen pendientes.

Validación del repositorio con 54 pruebas aprobadas y una prueba CUDA local omitida por incompatibilidad del controlador. Las comprobaciones CUDA se ejecutaron en Modal.
