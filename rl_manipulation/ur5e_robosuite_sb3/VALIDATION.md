# Validación ejecutada — 4 de diciembre de 2026

Entorno probado: Python 3.12; robosuite 1.5.2; MuJoCo 3.3.7; SB3 2.7.1;
Gymnasium 1.2.2; NumPy 1.26.4; SciPy 1.17.0; PyTorch 2.6.0+cpu.

- 480 conversiones pose→representación→pose: superadas para SE3, T+SO3, T+Q y DQ.
- 120 comparaciones independientes del mapa exponencial de SE3 con scipy.linalg.expm: superadas.
- Comprobación SB3 y reset con semilla repetida: superados en las 16 combinaciones de Lift, PickPlaceCan, NutAssemblySquare y Stack con las cuatro representaciones.
- Consignas cartesianas del OSC frente a composición local esperada: verificadas en esas 16 combinaciones.
- Observaciones DQ absolutas con acciones T+Q: comprobación SB3 superada.
- Entrenamiento DQ/DQ en PickPlaceCan: 64 transiciones con dos procesos, evaluación y guardado correctos.
- Entrenamiento SE3/SE3 en NutAssemblySquare: 32 transiciones, evaluación y guardado correctos.
- Recarga de mejor modelo DQ y su normalización, y evaluación de dos episodios: superada.
- Recarga de modelo final SE3, cambio de decoder a T+SO3 y evaluación de dos episodios: superada.
- Archivos Python: comprobación de sintaxis superada.

Estas pruebas son de integración. Los entrenamientos breves obtuvieron 0% de éxito;
no constituyen modelos entrenados para resolver las tareas. No se validó el visor
con pantalla ni la ejecución en el robot real.

## Exploración inicial de acciones

8192 acciones uniformes independientes en [-1,1] por representación; semilla 14.
Escalas iniciales: translation_step=0.01 y rotation_step_deg=3. Son escalas por componente.

| Representación | Media de traslación [mm] | Media de rotación [grados] |
|---|---:|---:|
| se3 | 9.6140 | 2.8782 |
| tso3 | 9.6147 | 2.8782 |
| tq | 9.6916 | 2.8703 |
| dq | 9.6081 | 2.8853 |

Estas cifras describen los valores por defecto del paquete. No son la
calibración previa del usuario ni garantizan igualdad completa de las distribuciones.
