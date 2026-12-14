# Auditoría PPO de crawl · 6888c364 · 14 de diciembre de 2026

**Resultado principal.** La función de retorno puede preferir quedarse quieto en el ensayo recto. En evaluación aleatoria, el actor final gana sobre todo por yaw. Es una inversión de preferencias medida en políticas congeladas. La causalidad durante PPO requiere una ablación.

Leí íntegramente `../fingers as legs.txt` y contrasté [§§III–VI y tablas I–III](https://arxiv.org/html/2609.17172v1) con el [sitio de ETH](https://srl-ethz.github.io/website-fingers-as-legs/), que indica que el código no está publicado. La demostración con hardware y la velocidad de trayectoria de 9,3 cm/s incluyen adaptación y otro protocolo. Recuperación y manipulación tienen políticas propias. No trasladé sus recompensas ni las de orientación de los controles ANYmal.

## Evidencia

El segmento terminó por presupuesto de 3600 s con 3624 × 24 × 4096 = 356 253 696 transiciones, antes de completar la base. Descargué 38 pares PT/JSON de `campaigns/crawl-base-43/run/audits` y `best_checkpoint.pt` (1000) a `outputs/crawl/crawl-base-43/recovered`. No hay pesos 300 ni 350 en ese directorio remoto. El 299 corresponde a 300 actualizaciones. El archivo etiquetado 0 es la instantánea inicial previa a actualizar.

Reproducción CPU determinista de 20 s, (0,05, 0, 0), sin aleatorización. Retorno integrado sin descuento. Inicial usa yaw 0 y lift 6,25. Final usa yaw 0,5 y lift 0,625. Los demás pesos son idénticos. Las últimas cuatro columnas son aportaciones con pesos finales.

| Actor | cm sobre rumbo inicial | Inicial | Final | Planar | Yaw | Lift | Direction |
|---|---:|---:|---:|---:|---:|---:|---:|
| Acción cero | 0,00 | 15,576 | 25,576 | 15,576 | 10,000 | 0 | 0 |
| 299 | 31,37 | 18,446 | 18,428 | 17,512 | 2,053 | 0,230 | −0,355 |
| 399 | −7,71 | 19,195 | 18,581 | 18,093 | 1,656 | 0,252 | −0,317 |
| 999 | 45,11 | 16,715 | 24,004 | 17,509 | 7,893 | 0,067 | −0,589 |
| 1000 | 45,61 | 16,829 | 24,007 | 17,520 | 7,876 | 0,078 | −0,587 |
| 2399 | 30,80 | 15,439 | 22,959 | 16,920 | 7,620 | 0,011 | −0,449 |
| 2499 | 7,33 | 14,577 | 24,234 | 15,744 | 9,690 | 0,004 | −0,071 |
| 3623 | 6,59 | 14,679 | 24,436 | 15,818 | 9,821 | 0,007 | −0,055 |

En reposo, 20·(exp(−0,05²/0,10²)+0,5) ≈ 25,576. Del 999 al final cambian yaw +1,928, planar −1,691, direction +0,535, footprint −0,467 y lift −0,060. Sin yaw y con lift bajo gana 999 por 1,496. Retirar direction invierte por poco el orden (24,593 frente a 24,491). Duplicar lift final no lo invierte (24,071 frente a 24,443). F60 apenas lo invierte (23,353 frente a 23,318). Ninguno de estos tres supera al control quieto para 999. Esto no predice cómo aprenderán nuevos actores.

Los 16 episodios aleatorios archivados por actor comparten comandos, semilla 34043 y duración completa, sin caídas. Reescalé lift desde su peso de evaluación (4,258 para 999), conservando yaw activo. Retorno final 15,188 → 16,871, mejora en 14/16 pares. Yaw 4,877 → 7,001, planar 12,665 → 12,672, direction −0,478 → −0,448. Con pesos iniciales 12,078 → 10,859. La velocidad proyectada en V cae de 4,90 a 4,11 cm/s y la participación de 7/16 a 1/16. La caída de marcha depende del comando. En recto 4,75 de los 6,59 cm finales ocurren en los primeros 2 s. Pitch medio 4,86° → 14,92°, roll 0,32° → 16,53°. Estas correlaciones no justifican añadir orientación.

Los registros Warp de 300/350 dan 43,9/43,8 cm. Ya en 400 hay −9,4 cm con 4,6 cm/s positivos en V. La mano puede girar y perder avance en el rumbo inicial. En 750/800/950 el medio soporta 28/12/2 %. El pulgar pasa de 49,3 % a 0,2 % entre 2450 y 2500, después de completar el descenso de lift en 2250. En el lote aleatorio de entrenamiento 3623 aún cargan pulgar y medio el 25 y 10 %.

**Aterrizajes.** Medí intervalos bajo 0,15 N entre muestras cargadas, posición mundial del site y ascenso sobre el mayor de ambos extremos. Como diagnóstico local, conté descargas ≥60 ms con ascenso ≥1 mm y cambio XY ≥2 mm. No es un objetivo ni identifica por sí solo impulso útil. Orden pulgar a meñique.

| Actor | Descargas completas | Sólo 20 ms | Con elevación y desplazamiento |
|---|---|---|---|
| 299 | 138/176/109/105/96 | 77/64/51/48/48 | 1/43/43/43/42 |
| 399 | 140/159/100/88/113 | 89/68/37/41/63 | 0/41/42/41/42 |
| 999 | 95/176/0/87/47 | 23/91/0/36/4 | 1/0/0/42/42 |
| 3623 | 0/30/0/16/10 | 0/27/0/10/8 | 0/0/0/1/0 |

El medio sí realiza excursiones en 299. El índice del 999 soporta 30,9 % de la carga, con 70,8 % del tiempo sobre umbral y ascenso mediano 0,13 mm. Su recuento exagera la marcha. En el meñique son 240 ms, 12,99 mm en XY y 2,52 mm de ascenso medianos. Una descarga breve puede incluir deslizamiento, rodadura o cruce del umbral.

## Contrato físico y matemático

- `env.py`, `mjlab_env.py`, `crawl.py`, `runner.py`. Actor por término, ocho muestras antiguas a recientes, inicial repetida. 20 q menos q asentada, gravedad unitaria y gyro en B (3+3), 20 acciones previas recortadas y comando en V (3). 49×8=392 → 512/256/128 ELU → 20. Crítico independiente 430 → 256/128/64 ELU → 1, historia más pose 7, twist 6, torque aplicado 20 y cinco normales. El estado interno de 613 no entra entero. Fase oculta. El ancho del crítico crawl, la referencia fija concreta y la representación privilegiada son elecciones locales.
- Target previo + 0,06·tanh(clip(a,±3)), intersección de límites, FIFO de un control y filtro discreto con α=1−exp(−2π·3·0,02). Después cuatro pasos de 5 ms. Recorte ±3 y discretización locales. Máximo 0,05970 rad/control. Rampa sin contacto ni gravedad del medio 2,839 rad/s en abducción frente a 2,5 medidos y 2,860/2,877 en PIP/DIP frente a 2,8. Son respuestas medidas bajo condiciones distintas, sin evidencia para imponer un límite duro.
- Kp MJCF ×18,7 da 37,4/37,4/18,7/14,96. No se conoce la base de rigidez de Isaac. Límites absolutos del actuador 3/3/1,5/1 Nm. Prevalecen los articulares 0,6/0,6/0,3/0,3 en pulgar y 1/0,2/0,3/0,3 en los otros aun con esfuerzo ×1,5. No hay equivalencia calibrada a 1 A. En recto del 999 al final, targets en límite 44,66 → 58,28 % de muestras articulares, torque al límite 8,83 → 0,60 %, |a|≥2,85 0,43 → 7,78 %. Dominan J4 de medio y pulgar. En entrenamiento el último indicador da 0,54 % en [0,1000) y 5,46 % en [3000,3624). No es clipping exacto.
- Reproduje sin diferencias el JSON de calibración de 4 s con 80 g. Postura manual local, targets fijos distintos de q asentada. V sigue qB⊗qoff, nivel sólo inicialmente, rumbo por orígenes distales índice–meñique. Los cinco sites se anclan individualmente por entorno al primer reward, persisten en resets y snapshots. En nominal el mayor desplazamiento del primer anchor sin módulo respecto al archivo es 0,0011 mm. La masa local es 570/650 g frente a 738/818 g del artículo. El módulo puntual en el CoM palmar es una aproximación.
- Tras 4 s de control cero desde el reset, normales sin/con módulo en N 2,06/0,69/0,57/1,05/1,22 y 2,47/0,72/0,61/1,14/1,43. Márgenes del CoM dentro del polígono 40,30/39,48 mm. Quitando por turno todos los contactos de un dedo, quedan −0,15/18,52/40,30/21,97/7,56 mm sin módulo y −2,11/18,98/39,48/22,97/5,93 con él. Despegar el pulgar requiere redistribución o dinámica. El medio es redundante en estática. Esto no prueba viabilidad dinámica ni límites de fricción.
- Ec. 1 implementada como −30 Σ(0,25 Δx²+Δy²+Δz²), metros en V. Ec. 2 usa velocidad instantánea relativa al movimiento rígido de la palma en cada site, con el término angular incluido. Fase acumulada módulo 2π, frecuencia lineal limitada de 1 a 3,5 Hz entre 0,02 y 0,16 m/s. EMA compleja de u_z exp(−iφ) con α=1/16. Se suma por dedo 0,015 por smoothstep cúbico de 0,005 a 0,015 m/s, si está en vuelo, cargó desde la última vuelta y la rapidez comandada alcanza 0,02. El wrap limpia memoria de carga, conserva EMA y admite carga actual. Reset o cambio explícito de comando borra los tres estados. Direction suma −0,5·max(0,−v_xy·ĉ) en vuelo sobre la misma rapidez mínima, sin exigir carga previa. Se usa la suma de normales de punta contra suelo, umbral ≥0,15 N, una interpretación local de fuerza.
- Tracking exp(−||error||²/ancho²) en V con anchos 0,10 y 0,225. Velocidad vertical −2, tasas xy −0,05, cambio de acción recortada −0,01, torque −2,5e−5 y aceleración por diferencias a 50 Hz −2,5e−7 sobre cuadrados. Otro contacto −1 binario. Integración por 0,02 s como en [Isaac Lab](https://github.com/isaac-sim/IsaacLab/blob/v2.2.0/source/isaaclab/isaaclab/managers/reward_manager.py). Termina por palma, roll >35°, pitch >30° en V o límite temporal 20 s. En entrenamiento se comprueba al final del control, en auditoría también en subpasos. Tilt, progreso adicional, penalización de límites y otras regularizaciones heredadas tienen aporte cero.
- Uniformes independientes x de 0 a 0,16, y ±0,16 m/s, yaw ±0,45 rad/s desde el inicio. Sólo se remuestrea al reset automático. El artículo especifica el reinicio al remuestrear, sin publicar cadencia ni aclarar si se oculta el comando yaw inicial. Su peso sí cambia de 0 a 0,5 en el paso 18000 por entorno. Lift 6,25 hasta ese punto, luego 6,25·10^(-(k−18000)/36000) hasta 0,625 en 54000. No hay evidencia para cambiar la cadencia.
- Base 8000 sin módulo y adaptación 5000 con 80 g, misma semilla, actor, crítico, estadísticas, Adam y exploración transferidos. Fricción absoluta [0,30, 1,30], ganancia [0,78, 1,22] y esfuerzo [1, 1,5] ya en base, escala compartida entre dedos por entorno. Desplazamiento del módulo ±10/10/15 mm en V sólo en adaptación. Masa y CoM palmares y sesgo IMU permanecen fijos en ambos presets pese a que el artículo los aleatoriza. Faltan rangos medidos. No inventé masa faltante, inercias, sesgos, fricción anisótropa ni ganancias por eje.

## PPO y auditoría de ejecución

- Coinciden 24 controles, 5 épocas, 4 minibatches, clip de política 0,2, γ=0,99, λ=0,95, entropía 0,005, Adam y LR inicial adaptativo 0,001. Gaussiana diagonal latente, log-probabilidad de la muestra antes del recorte, entropía analítica, media determinista en evaluación. Sin doble tanh. σ inicial exp(−0,7)=0,497, log σ aprendido acotado [−5,2], pesos de salida del actor N(0, 0,001²), bias cero. Ventajas normalizadas globalmente. GAE corta en caída o timeout y sólo estima el valor futuro en el segundo con el sucesor real anterior al reset.
- Para el contraste, sin atribuir estas versiones a ETH, usé [actor de RSL-RL 2.3.3](https://github.com/leggedrobotics/rsl_rl/blob/v2.3.3/rsl_rl/modules/actor_critic.py), [PPO](https://github.com/leggedrobotics/rsl_rl/blob/v2.3.3/rsl_rl/algorithms/ppo.py) y [ANYmal-D de Isaac Lab 2.2](https://github.com/isaac-sim/IsaacLab/blob/v2.2.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/anymal_d/agents/rsl_rl_ppo_cfg.py). Allí se usa σ inicial 1, inicialización Linear estándar, valor recortado con coeficiente 1, ajuste KL por minibatch hasta 0,01 de LR y corrección de timeout con el valor almacenado. Aquí MSE de valor sin recorte ×0,5, gradiente global máximo 1, KL gaussiana al terminar 20 pasos y LR ×/÷1,5 para KL <0,005 o >0,02 entre 1e−5 y 0,005. Son diferencias de implementación que el paper no resuelve.
- Normalizadores acumulativos con pseudocuenta unitaria, ε=1e−6 dentro de raíz y clip ±10. Se actualizan tras optimizar y quedan fijos en inferencia. La KL histórica omite el cambio inducido por las estadísticas. Añadí `ppo_kl_after_norm` y `ppo_norm_kl` sin cambiar la regla de LR. No se puede reconstruir esta deriva histórica exacta sin los rollouts.
- [FunctionCall.get(0)](https://modal.com/docs/reference/modal.FunctionCall) consulta sin esperar. El SDK instalado 1.7.0 lanza el TimeoutError de Python al quedar pendiente. Se trataba como fallo, porque se esperaba la clase de Modal. El volumen contiene 38 informes completos (114000 controles frente a 66000 contabilizados). Las tres semillas por informe fijo duplican el mismo ensayo determinista. El mejor válido sigue siendo 999. Corregí el sondeo de crawl, manteniendo errores terminales específicos y vencimiento del runner. La última auditoría puede llegar tras el cierre del segmento. El ranking CPU no revierte PPO.
- También alineé el umbral inclusivo en métricas crawl y paridad, añadí `scripts/audit_crawl.py`, evaluación opcional con pesos comunes y el preset Y0. No cambié los presets previos ni la dinámica de DWM.

## Experimento propuesto

Primero una réplica pareada base/Y0 hasta 3000 actualizaciones, cruzando ambos cambios y el deterioro visto hacia 2500. Y0 conserva comandos y aleatorización y sólo quita el premio de yaw. Es diagnóstico, no una política de giro para despliegue. Comparar el final predefinido, además de los registros de 300, 750, 1000, 2250 y 2500. Evaluar velocidad proyectada, error de giro, cinco dedos con ≥3 aterrizajes y ≥5 % del tiempo, variante no ungueal <64°, peor plantado, caídas, deslizamiento, carga y excursiones. Si preserva avance a costa del giro, probar D0 a yaw normal. Después F60 para postura y L2 para ritmo. El artículo favorece D0 en participación y F60 sobre L2 en plantado, sin ventaja independiente clara en velocidad. Un piloto con semilla 43 no sustituye las doce semillas emparejadas × 8000 actualizaciones × 256 episodios aleatorizados de §VI-A.

Desde la raíz del repositorio, con perfil Modal configurado. Estos comandos despliegan la app compartida e inician dos campañas nuevas. El bloque no se ejecutó durante la auditoría.

```bash
set -e
source .venv/bin/activate
export PYTHONPATH=src:outputs/repositories/mjlab_research/src
export OMP_NUM_THREADS=1
modal run cloud/modal_app.py::preflight --config crawl_base --mode crawl_smoke
modal deploy cloud/modal_app.py
for arm in base y0; do
  run="crawl-43-yaw-pilot-$arm"
  wuji-dwm campaign start "$run" --config "crawl_$arm" --seed 43 --hours 2 \
    --max-iterations 3000 --segment-minutes 90 --checkpoint-minutes 10
  wuji-dwm campaign status "$run" --watch
  out="outputs/crawl/$run"
  wuji-dwm campaign download "$run" --checkpoint final --output "$out"
  python -c 'import json,sys; assert json.load(open(sys.argv[1]))["actor_updates"] == 3000' "$out/checkpoint_meta.json"
  python scripts/evaluate_crawl.py "$out/final_checkpoint.pt" --common-weights \
    --episodes 256 --seed 34043 --output "$out/common"
done
```

Para repetir el análisis histórico local, con los archivos recuperados presentes, usar el mismo entorno y ejecutar `python scripts/audit_crawl.py outputs/crawl/crawl-base-43 outputs/replay43.json`. El [resultado local](../outputs/replay43.json) conserva los términos sin redondear, los 16 pares aleatorios y los diagnósticos por dedo y articulación.

## Verificación

44 pruebas pasaron con `pytest -q tests/test_crawl.py tests/test_ppo_locomotion.py tests/test_learning.py tests/test_campaign.py`. Incluyen reset, presión en el umbral, velocidad mediante jacobianos independientes, PPO, KL, sondeo simulado y paridad por término en Warp CPU con y sin módulo. El evaluador común reprodujo 18,428112 para 299.

Para el 999 comparé 32 controles restaurando el estado CPU en cada paso. Sin discrepancias de contacto geométrico, carga, conteo, etiqueta de superficie ni seguridad. Error absoluto máximo qpos 4,83·10⁻⁷ o menor, normal 0,000935 N en [Warp CPU](../outputs/parity43_cpu.json) y 0,000952 N en [Warp CUDA](../outputs/parity43_cuda.json). El driver local resultó incompatible con PyTorch. Ejecuté CUDA en una [H100 efímera de Modal](https://modal.com/apps/murobotics-ai-9230/main/ap-gcd99DNxI8wC6vDMWkvhMR). El ensayo comprueba transiciones emparejadas, sin demostrar equivalencia de episodios libres largos, física real ni convergencia. No hubo entrenamiento ni despliegue persistente.
