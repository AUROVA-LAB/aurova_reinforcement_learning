# UR5e + Robotiq 3F: robosuite con SB3 y representaciones de poses

Base para entrenar **políticas nuevas de tareas completas** con PPO. Se pueden
cambiar por separado la representación de observaciones y la de acciones.
ROS2 y la ejecución sobre el UR5e físico quedan para una integración posterior.

## Qué está implementado

- UR5e con `RobotiqThreeFingerGripper`, cierre conjunto de los tres dedos.
- Tareas `Lift`, `PickPlaceCan`, `NutAssemblySquare` y `Stack`.
- Observaciones y acciones SE(3), T+SO(3), T+Q y DQ de ocho componentes.
- Convención matricial suministrada: **[phi, rho]**, rotación primero.
- Acciones T+Q/DQ: **sumar a la identidad, normalizar y componer localmente**.
- Adaptador Gymnasium con éxito como `terminated` y horizonte como `truncated`.
- PPO con varios procesos, evaluación, checkpoints, curvas CSV y normalización.
- Evaluación con semillas de escenarios emparejadas y cambio de decoder matricial.
- Exploración de magnitudes físicas antes de entrenar.

El script original `demo_random_action.py` solo muestra acciones aleatorias y se
detiene en el primer paso por su `raise`. Esta base lo sustituye para entrenar;
no modifica el original.

## Instalación

Usar un entorno separado con Python 3.11 o 3.12. La validación se ha hecho en
Linux con Python 3.12, PyTorch 2.6.0 CPU, robosuite 1.5.2 y MuJoCo 3.3.7.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

También puede utilizarse una instalación adecuada de PyTorch con CUDA. MuJoCo
en esta configuración se ejecuta en CPU; `--device cuda` cambia el dispositivo
de la red, no convierte los entornos en simulación GPU. Para una MLP pequeña,
empezar con `--device cpu` y 4–8 procesos es una opción razonable.

MuJoCo se fija a 3.3.7 porque la combinación probada con MuJoCo 4.1.0 fallaba al
resolver las articulaciones de robosuite. En Linux, si la instalación de `evdev`
requiere compilar, hace falta un compilador C; si Python intenta usar un `clang`
ausente y hay GCC instalado, utilizar `CC=gcc CXX=g++` al ejecutar pip.

Ejecutar los comandos siguientes desde la carpeta que contiene estos archivos.

## Primera comprobación

```bash
python train_sb3.py check --task PickPlaceCan --observation-name se3 --action-name se3
python train_sb3.py check --task NutAssemblySquare --observation-name dq --action-name dq
python explore_actions.py --samples 8192
```

Las dos primeras órdenes comprueban la interfaz SB3 y que repetir una semilla
reproduzca el reset. La tercera mide acciones uniformes en [-1,1], sin entrenar.
En un servidor sin pantalla se validó utilizando `MUJOCO_GL=egl`.

## Convenciones

| Nombre CLI | Pose codificada | Acción del brazo | Acción total con pinza |
|---|---|---:|---:|
| `se3` | [phi, rho], rho = J(phi)^(-1) t | 6 | 7 |
| `tso3` | [phi, t] | 6 | 7 |
| `tq` | [tx, ty, tz, qw, qx, qy, qz] | 7 | 8 |
| `dq` | [qr_w, qr_x, qr_y, qr_z, qd_w, qd_x, qd_y, qd_z] | 8 | 9 |

DQ significa el **elemento de ocho componentes**, sin logaritmo de DQ.
Se utiliza qd = 0.5 (0,t) ⊗ qr. La normalización de DQ impone
||qr|| = 1 y qr·qd = 0. Para observaciones, el signo se elige con qr_w >= 0,
cambiando simultáneamente las dos partes del DQ.

Los mapas matriciales son equivalentes NumPy de las fórmulas suministradas,
utilizando la rama principal del vector de rotación de SciPy y una fórmula
estable de J alrededor de cero. No se incluye aquí una intervención compensada.

Todas las acciones de pose producen un incremento **en el TCP actual**:

    T_world_tcp_des = T_world_tcp_measured @ DeltaT

Para matrices:

| | SE(3) | T+SO(3) |
|---|---|---|
| Traslación deseada | p + R J(phi) rho | p + R rho |
| Rotación deseada | R Exp(phi) | R Exp(phi) |

La conversión al `OSC_POSE` de robosuite es explícita. Se usa el mismo **site del
TCP** para posición y orientación; no se mezcla la posición del site con la
orientación del cuerpo del efector. OSC recibe los incrementos en mundo con
actualización desde la pose medida. Las consignas deseadas se comprobaron
numéricamente contra estas ecuaciones.

La última acción g controla conjuntamente los dedos: valores positivos cierran,
negativos abren, y cero conserva la consigna. En el modelo de robosuite, es una
entrada a un acumulador limitado a [-1,1], no una apertura absoluta. Ese estado
conocido del acumulador se añade a la observación. En la futura implementación
ROS2 habrá que reproducir esta semántica y ajustar la respuesta de la pinza.

## Observaciones de las tareas completas

Por defecto, `--pose-mode relative` codifica dos transformaciones:

1. T_tcp^(-1) T_objeto.
2. T_tcp^(-1) T_referencia_destino.

Todas las transformaciones están inicialmente expresadas en el mismo mundo
MuJoCo. La referencia de destino es el compartimento de la lata, la base del
poste, el cubo de apoyo o una referencia virtual de elevación para `Lift`.
Es una referencia de la escena, no una nueva definición de éxito ni una pose
final única del objeto. La orientación del compartimento no añade un requisito
de orientación al criterio de éxito original de pick-and-place.

Con `--pose-mode absolute` se codifican TCP, objeto y referencia en la base del
robot. Esta variante tiene tres bloques de pose y necesita su propio entrenamiento.

Se añaden las mismas características en todas las representaciones:
cos(q), sin(q), velocidades del brazo y consigna acumulada de la pinza.
Se excluyen poses cartesianas duplicadas y los once estados simulados de los dedos.
Con observaciones relativas, las dimensiones son 31 (`se3`/`tso3`), 33 (`tq`) y
35 (`dq`). Con observaciones absolutas son 37, 40 y 43, respectivamente.

En simulación las poses proceden del estado real de MuJoCo. Para el robot físico
se sustituirán por poses estimadas/calibradas. La normalización de entradas aquí
es `VecNormalize` con estadísticas de entrenamiento; no se afirma que reproduzca
los límites fijos [-1,1] de tus experimentos anteriores. Las estadísticas se
guardan con cada modelo y se congelan durante la evaluación.

## Escalas de acciones

Los valores iniciales son explícitos y configurables. Las escalas son **por
componente**, no límites de la norma del movimiento. No se han importado tus
tablas de calibración anteriores.

Con `--translation-step 0.01 --rotation-step-deg 3`:

| Acción | Escala de coeficientes de traslación | Escala de coeficientes de rotación |
|---|---|---|
| `se3` / `tso3` | 0.01 para cada rho | 3 grados en radianes para cada phi |
| `tq` | 0.01 para cada t | (3 grados en radianes)/2 para cada componente de delta_q |
| `dq` | 0.005 para cada componente dual | (3 grados en radianes)/2 para cada componente real |

Para T+Q, la identidad es [0,0,0,1,0,0,0]. Para DQ es [1,0,0,0,0,0,0,0].
Se suma la salida escalada a estas identidades antes de normalizar. El factor 1/2
en los valores por defecto busca equivalencia física de primer orden alrededor
de la identidad; la normalización hace que la equivalencia no sea exacta.

`--action-translation-scale` y `--action-rotation-scale` sobrescriben las escalas
de coeficientes de la fila correspondiente, tanto al explorar como al entrenar.
Para DQ, la primera sobrescribe la parte dual y la segunda la parte real.
Ejemplo para probar tus escalas medidas:

```bash
python explore_actions.py --representation dq --action-translation-scale 0.01 --action-rotation-scale 0.001
```

Este ejemplo no afirma que esos valores estén equilibrados en esta integración.
La exploración incluida mide medias, desviaciones, percentiles y máximos.
Los límites de transporte de OSC son 0.05 m y 0.5 rad por componente. Si una
representación los excede, el adaptador falla explícitamente; no recorta el
movimiento y altera silenciosamente la comparación.

## Entrenar políticas nuevas

Comenzar con `Lift` para comprobar que la combinación brazo/pinza aprende el
agarre. Es una comprobación previa; para el artículo, pick-and-place, apilado y
ensamblaje aportan diferencias más útiles entre tareas completas.

```bash
python train_sb3.py train --task Lift --observation-name se3 --action-name se3 --n-envs 8 --out runs/lift_se3_seed14
python train_sb3.py train --task PickPlaceCan --observation-name se3 --action-name se3 --n-envs 8 --total-timesteps 3000000 --seed 14 --out runs/pick_se3_seed14
python train_sb3.py train --task PickPlaceCan --observation-name tq --action-name tq --n-envs 8 --total-timesteps 3000000 --seed 14 --out runs/pick_tq_seed14
python train_sb3.py train --task NutAssemblySquare --observation-name dq --action-name dq --n-envs 8 --total-timesteps 3000000 --seed 14 --out runs/nut_dq_seed14
```

PPO utiliza por defecto 8 entornos, 512 pasos por entorno, batch 1024,
10 épocas, learning rate 1e-4 y MLP [256,256]. Los tres millones de transiciones
son un presupuesto inicial configurable, no una garantía de convergencia.
La recompensa es la recompensa densa original de cada tarea, idéntica entre
representaciones. La política aprende conjuntamente movimiento y mando de pinza.
El ensamblaje completo puede necesitar más presupuesto o un currículo común
de posiciones iniciales si no aprende a agarrar y alinear.

Para aislar observaciones puede mantenerse una acción común:

```bash
python train_sb3.py train --task PickPlaceCan --observation-name dq --action-name se3 --out runs/pick_obsdq_actse3_seed14
```

También puede fijarse una observación común y variar la acción. Comparar solo
`se3/se3` contra `dq/dq` cambia ambas cosas simultáneamente.

Repetir cada configuración con tus semillas de entrenamiento. Utilizar el mismo
presupuesto de transiciones, distribución de escenarios, horizonte, recompensa
y criterio de éxito. Para una comparación orientada al artículo conviene evaluar
también el checkpoint al mismo presupuesto, además del mejor por recompensa.
La mayor dimensión de acciones T+Q/DQ introduce direcciones redundantes y cambia
la exploración; esa diferencia se debe describir, aunque el movimiento medio
de las acciones aleatorias esté equilibrado.

## Evaluación

```bash
python train_sb3.py evaluate --run runs/pick_se3_seed14 --episodes 100 --seed 10000
python train_sb3.py evaluate --run runs/pick_se3_seed14 --episodes 5 --seed 10000 --render
python train_sb3.py evaluate --run runs/pick_se3_seed14 --checkpoint final --episodes 100 --seed 10000
```

Se guardan éxito, retorno, pasos, tiempo simulado, truncación y métricas de
acoplamiento por episodio en CSV. El tiempo es pasos/control_freq, no tiempo de
pared del ordenador. Si no existe evaluación intermedia, usar `--checkpoint final`.
No se guardan en esta versión trayectorias a 100 Hz como en tus pickles anteriores.

Cada episodio utiliza `seed + indice`, independientemente de los episodios
anteriores. Para comparar, reutilizar la misma secuencia en todas las políticas.
Eso empareja los escenarios de esta configuración; no implementa por sí solo
una distribución de generalización fuera del rango de entrenamiento.

Intercambio SE(3) -> T+SO(3), manteniendo pesos, observaciones y escalas:

```bash
python train_sb3.py evaluate --run runs/pick_se3_seed14 --checkpoint final --decoder tso3 --episodes 100 --seed 10000
```

La intervención inversa usa `--decoder se3` sobre una política de acción `tso3`.
Esta opción se define solo para acciones matriciales de seis componentes.
La métrica c = ||(J(phi)-I)rho|| utiliza la misma acción física escalada.
Para T+Q y DQ esa columna queda en NaN: no se le asigna falsamente el mismo
significado geométrico.

## Archivos de cada entrenamiento

- `config.json`: representaciones, marcos, escalas, dimensiones y versiones.
- `logs/progress.csv`: curvas de PPO y evaluaciones.
- `best/best_model.zip` y `best/vecnormalize.pkl`: mejor modelo por recompensa
  de evaluación y sus estadísticas de entrada correspondientes.
- `final_model.zip` y `final_vecnormalize.pkl`: modelo al terminar y sus estadísticas.
- `checkpoints/`: modelos y estadísticas intermedias.
- `evaluations/evaluations.npz`: evaluaciones intermedias de SB3.

Nunca usar las estadísticas finales con un modelo `best` de otro momento.
La orden de evaluación selecciona automáticamente cada pareja correcta.

## Elección de tareas para el UR5e con 3F

| Tarea | Utilidad | Preparación física posterior |
|---|---|---|
| `Lift` | Comprobar aprendizaje del agarre | Cubo accesible a los tres dedos |
| `PickPlaceCan` | Agarrar, transportar y liberar | Objeto y recipiente equivalentes |
| `Stack` | Colocación con precisión y contacto | Dos bloques con geometría replicable |
| `NutAssemblySquare` | Alineación angular e inserción | Tuerca y poste accesibles a la 3F |

Antes de un entrenamiento largo de ensamblaje, comprobar visualmente que los
dedos pueden agarrar el asa de la tuerca sin chocar con mesa/poste. Que robosuite
permita construir el entorno no demuestra que esa combinación resuelva la tarea.
Si se adapta el asa o la holgura para tu pinza, utilizar la misma geometría en
simulación, en real y en todas las representaciones, y describir la adaptación.

La posterior transferencia exige el mismo TCP, marcos, orden de componentes,
frecuencia, semántica de la pinza y normalización. El OSC simulado produce
torques internamente; en el UR5e se implementará un seguidor de consignas
cartesianas con respuesta comparable. Este paquete no incluye un nodo ROS2.
La aleatorización de dinámica, ruido y latencia queda como siguiente etapa
después de verificar aprendizaje nominal; todavía no está activada aquí.

## Archivos fuente

- `train_sb3.py`: entrenamiento, evaluación y comprobación de entorno.
- `robosuite_env.py`: Gymnasium, robot/pinza y conversión al controlador.
- `pose_maps.py`: codificación y conversión de poses.
- `project_representations.py`: poses de cada tarea y acciones de las cuatro variantes.
- `lie_actions.py`: jacobiano de SO(3) y decodificación local auxiliar.
- `representations.py`: contrato para otras variantes propias.
- `explore_actions.py`: comprobación previa de escalas físicas.

Documentación oficial consultada:

- https://robosuite.ai/docs/modules/controllers.html
- https://robosuite.ai/docs/modules/environments.html
- https://robosuite.ai/docs/source/robosuite.models.grippers.html
- https://robosuite.ai/docs/algorithms/sim2real.html
- https://stable-baselines3.readthedocs.io/en/master/guide/custom_env.html
