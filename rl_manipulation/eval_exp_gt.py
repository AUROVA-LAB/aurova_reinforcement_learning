"""Evalúa episodios, métricas geométricas g_t y figuras en graficas.

Hipótesis 4 (análisis contrafactual, sin ejecutar el robot):
    g_t = ||p_g - (p + R rho)|| - ||p_g - (p + R V(phi) rho)||.
g_t > 0 favorece SE3; g_t < 0 favorece T+SO3. No mide la mejora
real ejecutada ni demuestra una ventaja de aprendizaje.

Salidas nuevas: gt_por_paso.csv, gt_por_fase.csv, metricas_por_episodio.csv,
06_gt_direccion.(png/pdf), 07_gt_por_fase.(png/pdf).
Fases: tercios temporales del registro (no umbrales de distancia).
Requiere objetivo fijo, cuaterniones [qw,qx,qy,qz], pose y objetivo en
el mismo marco, y acciones físicas [phi (rad), rho (m)] en marco local.
En main() indica si cada pose se registra antes o después de su acción.
La comparación lambda es de un paso desde los estados registrados, no un
rollout de la política con otro decodificador.


Configura el experimento, el periodo de muestreo y el orden de las acciones en main().
Las bandas temporales son percentiles entre episodios, no intervalos de confianza.
"""

import csv
import math
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def to_numpy(value):
    """Acepta arrays NumPy y tensores, también si están en GPU."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def sample_rows(values, width):
    if isinstance(values, (list, tuple)):
        values = np.stack([to_numpy(value) for value in values])
    else:
        values = to_numpy(values)
    values = np.asarray(values, dtype=float)
    if values.ndim == 3 and values.shape[1] == 1:
        values = values[:, 0, :]
    if values.ndim != 2 or values.shape[1] != width or not len(values):
        raise ValueError(f"Se esperaba un array no vacío [T, {width}]; recibido {values.shape}")
    if not np.all(np.isfinite(values)):
        raise ValueError("Hay NaN o infinito en los datos")
    return values


def qmul(a, b):
    """Producto de Hamilton, escalar primero; admite lotes."""
    aw, av = a[..., :1], a[..., 1:]
    bw, bv = b[..., :1], b[..., 1:]
    return np.concatenate((aw * bw - np.sum(av * bv, axis=-1, keepdims=True),
                           aw * bv + bw * av + np.cross(av, bv)), axis=-1)


def qconj(q):
    return q * np.array([1., -1., -1., -1.])


def rotation_vectors(q):
    """Log SO(3) de menor ángulo; q y -q dan el mismo giro salvo eje a pi."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(q[..., :1] < 0, -q, q)
    v = q[..., 1:]
    s = np.linalg.norm(v, axis=-1)
    theta = 2 * np.arctan2(s, np.clip(q[..., 0], 0., 1.))
    factor = np.divide(theta, s, out=np.full_like(s, 2.), where=s > 1e-12)
    return v * factor[..., None]


def pose_errors(poses, target):
    ep = np.linalg.norm(poses[:, :3] - target[:3], axis=1)
    er = np.linalg.norm(rotation_vectors(qmul(poses[:, 3:], qconj(target[3:]))), axis=1)
    return ep, er


def error(p1, p2):
    return pose_errors(to_numpy(p1), to_numpy(p2).reshape(7))


def norm_stats(out, name, vectors, weights, unit):
    magnitudes = np.linalg.norm(vectors, axis=1)
    keys = ("mean", "rms", "p95", "max")
    if not len(magnitudes):
        out.update({f"{name}_{k}_{unit}": math.nan for k in keys})
        out[f"{name}_squared_integral"] = math.nan
        out[f"{name}_support_s"] = 0.
        return
    support = float(np.sum(weights))
    out[f"{name}_mean_{unit}"] = float(np.sum(weights*magnitudes)/support)
    out[f"{name}_rms_{unit}"] = float(np.sqrt(np.sum(weights*magnitudes**2)/support))
    out[f"{name}_p95_{unit}"] = float(np.percentile(magnitudes, 95))
    out[f"{name}_max_{unit}"] = float(np.max(magnitudes))
    out[f"{name}_squared_integral"] = float(np.sum(weights*magnitudes**2))
    out[f"{name}_support_s"] = support


def coupling_samples(actions, tau_p=1e-5, tau_r=1e-4):
    """
    actions: [T, 6], orden usado aquí: [phi_x, phi_y, phi_z, rho_x, rho_y, rho_z].
    Comprueba que saved_actions utiliza este orden y está escalado a unidades físicas.
    rho: metros; phi: vector de rotación en radianes.

    tau_p y tau_r sólo identifican acciones combinadas significativas.
    """
    actions = np.asarray(actions, dtype=float)

    if actions.ndim != 2 or actions.shape[1] != 6 or len(actions) == 0:
        raise ValueError("Se necesita un array no vacío de forma [T, 6]")

    if not np.all(np.isfinite(actions)):
        raise ValueError("Las acciones contienen NaN o infinito")

    phi = actions[:, :3]
    rho = actions[:, 3:]

    translation = np.linalg.norm(rho, axis=1)
    theta = np.linalg.norm(phi, axis=1)

    # A = (1-cos(theta))/theta², estable incluso para theta = 0.
    A = 0.5 * np.sinc(theta / (2 * np.pi))**2

    # B = (theta-sin(theta))/theta³.
    B = np.empty_like(theta)
    small = theta < 1e-4

    B[small] = (
        1/6
        - theta[small]**2 / 120
        + theta[small]**4 / 5040
    )
    B[~small] = (
        (theta[~small] - np.sin(theta[~small]))
        / theta[~small]**3
    )

    cross = np.cross(phi, rho)

    difference = (
        A[:, None] * cross
        + B[:, None] * np.cross(phi, cross)
    )

    c = np.linalg.norm(difference, axis=1)

    combined = (translation > tau_p) & (theta > tau_r)

    # Ángulo con el eje, entre 0° y 90°:
    # paralelo y antiparalelo cuentan ambos como alineados.
    axis_angles = np.full(len(actions), np.nan)
    if np.any(combined):
        cos_angle = (
            np.sum(rho[combined] * phi[combined], axis=1)
            / (translation[combined] * theta[combined])
        )
        axis_angle = np.degrees(
            np.arccos(np.clip(np.abs(cos_angle), 0, 1))
        )
        axis_angles[combined] = axis_angle

    return {"difference": difference, "translation": translation, "theta": theta, "c": c,
            "combined": combined, "axis_angle": axis_angles}


def coupling_metrics(actions, tau_p=1e-5, tau_r=1e-4):
    values = coupling_samples(actions, tau_p, tau_r)
    translation, theta, c, combined, angles = (
        values[key] for key in ("translation", "theta", "c", "combined", "axis_angle")
    )
    alignment = float(np.mean(angles[combined])) if np.any(combined) else np.nan

    denominator = np.sum(translation)

    return {
        "coupling_mean_mm": float(np.mean(c) * 1000),
        "coupling_p95_mm": float(np.percentile(c, 95) * 1000),
        "coupling_relative": (
            float(np.sum(c) / denominator)
            if denominator > 1e-10 else np.nan
        ),
        "rotation_per_action_mean_deg": float(
            np.degrees(np.mean(theta))
        ),
        "rotation_per_action_p95_deg": float(
            np.degrees(np.percentile(theta, 95))
        ),
        "combined_actions_fraction": float(np.mean(combined)),
        "axis_angle_mean_deg": alignment,
    }



GT_PHASES = ("inicio", "aproximacion", "final")


def rotate_vectors(q, vectors):
    """R(q) v con cuaterniones escalar primero, normalizados aquí."""
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError("Cuaternión nulo en una pose utilizada para g_t")
    q = q / norms
    cross = 2 * np.cross(q[:, 1:], vectors)
    return vectors + q[:, :1] * cross + np.cross(q[:, 1:], cross)


def directional_coupling_samples(poses, actions, target, dt=0.01,
                                 pose_action_alignment="pre", gt_epsilon_m=1e-9):
    """Compara los dos decodificadores con el MISMO estado y acción.

    pre: trajectory[i] es el estado ANTES de saved_actions[i]. Se admiten
         N o N-1 acciones para N poses; el estado final sin acción se omite.
    post: trajectory[i] es el estado DESPUÉS de saved_actions[i]. Requiere
          N poses y N acciones; usa (trajectory[i-1], saved_actions[i]) para
          i >= 1. Omite la acción 0 porque falta su estado inicial.
    No interpola, repite ni infiere correspondencias entre frecuencias.
    """
    poses, actions = sample_rows(poses, 7), sample_rows(actions, 6)
    target = to_numpy(target).reshape(7)
    if not np.all(np.isfinite(target)):
        raise ValueError("El objetivo contiene NaN o infinito")
    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(gt_epsilon_m) or gt_epsilon_m < 0:
        raise ValueError("dt debe ser positivo y gt_epsilon_m no negativo")
    n = len(poses)
    if pose_action_alignment == "pre":
        if len(actions) not in (n, n - 1):
            raise ValueError(f"g_t: {n} poses y {len(actions)} acciones; se esperan N o N-1 acciones en modo pre")
        indices = np.arange(len(actions))
        states, paired_actions = poses[indices], actions
    elif pose_action_alignment == "post":
        if len(actions) != n:
            raise ValueError("g_t en modo post requiere N poses y N acciones")
        indices = np.arange(1, n)
        states, paired_actions = poses[:-1], actions[1:]
    else:
        raise ValueError("pose_action_alignment debe ser pre o post")
    if not len(indices):
        raise ValueError("No hay pares estado-acción para calcular g_t")

    coupling = coupling_samples(paired_actions)
    rho = paired_actions[:, 3:]
    dp_sep = rotate_vectors(states[:, 3:], rho)
    dp_coupling = rotate_vectors(states[:, 3:], coupling["difference"])
    p_sep = states[:, :3] + dp_sep
    p_se3 = p_sep + dp_coupling
    distance_before = np.linalg.norm(target[:3] - states[:, :3], axis=1)
    distance_sep = np.linalg.norm(target[:3] - p_sep, axis=1)
    distance_se3 = np.linalg.norm(target[:3] - p_se3, axis=1)
    g = distance_sep - distance_se3

    # Fases respecto al tiempo de los estados PREVIOS, sobre el registro
    # completo cortado; no se reclasifica según el signo o tamaño de g_t.
    state_indices = indices if pose_action_alignment == "pre" else indices - 1
    denominator = max(n - 1, 1)
    phase_number = np.minimum((3 * state_indices / denominator).astype(int), 2)
    phases = np.asarray(GT_PHASES)[phase_number]
    out = {
        "action_index": indices, "state_index": state_indices,
        "time_s": state_indices * dt, "phase": phases,
        "g_m": g, "coupling_m": coupling["c"],
        "distance_before_m": distance_before,
        "distance_sep_m": distance_sep, "distance_se3_m": distance_se3,
        "progress_sep_m": distance_before - distance_sep,
        "progress_se3_m": distance_before - distance_se3,
        "positive": g > gt_epsilon_m,
        "negative": g < -gt_epsilon_m,
        "neutral": np.abs(g) <= gt_epsilon_m,
    }
    # Todos parten de su estado observado: no simula nuevas trayectorias.
    for key, weight in (("0", 0.), ("05", 0.5), ("1", 1.)):
        p_next = p_sep + weight * dp_coupling
        distances = np.linalg.norm(target[:3] - p_next, axis=1)
        out[f"distance_lambda_{key}_m"] = distances
        out[f"progress_lambda_{key}_m"] = distance_before - distances
    return out


def directional_coupling_metrics(values, mask=None):
    """Estadísticos dentro de UN episodio o UNA fase; g en milímetros."""
    if mask is None:
        mask = np.ones(len(values["g_m"]), dtype=bool)
    g = values["g_m"][mask] * 1000
    out = {"gt_n_steps": int(len(g))}
    for stat in ("mean", "median", "p05", "p95", "min", "max", "std", "abs_mean"):
        out[f"gt_{stat}_mm"] = math.nan
    for category in ("positive", "negative", "neutral"):
        out[f"gt_{category}_pct"] = (
            float(100 * np.mean(values[category][mask])) if len(g) else math.nan
        )
    if len(g):
        statistics = (np.mean(g), np.median(g), np.percentile(g, 5),
                      np.percentile(g, 95), np.min(g), np.max(g), np.std(g),
                      np.mean(np.abs(g)))
        for stat, value in zip(("mean", "median", "p05", "p95", "min", "max", "std", "abs_mean"), statistics):
            out[f"gt_{stat}_mm"] = float(value)
    for key in ("0", "05", "1"):
        progress = values[f"progress_lambda_{key}_m"][mask]
        out[f"progress_lambda_{key}_mean_mm"] = float(1000 * np.mean(progress)) if len(progress) else math.nan
    return out


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_gt_outputs(episode_results, plot_data, exp_path, configuration):
    """Por prueba y por fase; pasos en streaming para limitar memoria."""
    write_csv(os.path.join(exp_path, "metricas_por_episodio.csv"), episode_results)
    phase_rows = []
    with open(os.path.join(exp_path, "gt_por_paso.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = None
        for result, item in zip(episode_results, plot_data):
            values = item.get("gt")
            if values is None:
                continue
            metadata = {"episode_id": result["episode_id"], "success": result["success"], **configuration}
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=[*metadata, *values])
                writer.writeheader()
            for i in range(len(values["g_m"])):
                writer.writerow({**metadata, **{key: column[i] for key, column in values.items()}})
            for phase in GT_PHASES:
                mask = values["phase"] == phase
                phase_rows.append({**metadata, "phase": phase,
                                   **directional_coupling_metrics(values, mask)})
    write_csv(os.path.join(exp_path, "gt_por_fase.csv"), phase_rows)


def plot_directional_coupling(plot_data, folder, label):
    items = [item["gt"] for item in plot_data if item.get("gt") is not None]
    if not items:
        return
    g = np.concatenate([item["g_m"] for item in items]) * 1000
    means = [directional_coupling_metrics(item)["gt_mean_mm"] for item in items]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes[0, 0].step(np.sort(g), np.arange(1, len(g) + 1) / len(g), where="post")
    axes[0, 0].axvline(0, color="black", linewidth=0.8)
    axes[0, 0].set(xlabel="g_t [mm]", ylabel="Fracción acumulada de pasos")
    axes[0, 1].hist(means, bins=min(25, max(1, len(means))))
    axes[0, 1].axvline(0, color="black", linewidth=0.8)
    axes[0, 1].set(xlabel="Media de g_t por episodio [mm]", ylabel="Episodios")
    # Tiempo normalizado sólo para comparar las fases; cada episodio pesa igual.
    edges = np.linspace(0, 1, 31)
    binned = np.full((len(items), 30), np.nan)
    for row, item in enumerate(items):
        times = item["time_s"]
        normalized = times / times[-1] if times[-1] > 0 else np.zeros(len(times))
        bins = np.minimum(np.searchsorted(edges, normalized, side="right") - 1, 29)
        for column in np.unique(bins):
            binned[row, column] = np.mean(item["g_m"][bins == column]) * 1000
    valid = np.any(np.isfinite(binned), axis=0)
    x = ((edges[:-1] + edges[1:]) / 2)[valid]
    low, median, high = np.nanpercentile(binned[:, valid], [25, 50, 75], axis=0)
    axes[1, 0].fill_between(x, low, high, alpha=0.25, label="P25–P75 entre episodios")
    axes[1, 0].plot(x, median, label="Mediana de medias por intervalo")
    axes[1, 0].axhline(0, color="black", linewidth=0.8)
    axes[1, 0].set(xlabel="Fracción del tiempo analizado", ylabel="g_t [mm]")
    axes[1, 0].legend(fontsize=7)
    for key, name, color in (("positive", "SE3 más cerca", "#258276"),
                              ("negative", "Separado más cerca", "#c55a38"),
                              ("neutral", "Dentro de epsilon", "gray")):
        per_episode = [100 * np.mean(item[key]) for item in items]
        axes[1, 1].scatter(np.arange(1, len(items) + 1), per_episode,
                           s=12, label=name, color=color)
    axes[1, 1].set(xlabel="Índice del episodio", ylabel="Pasos del episodio [%]", ylim=(-2, 102))
    axes[1, 1].legend(fontsize=7)
    for ax in axes.flat:
        ax.grid(alpha=0.25)
    fig.suptitle(label + " · Ayuda geométrica inmediata: g_t > 0 favorece SE3\n"
                 "Comparaciones contrafactuales de un paso, sin ejecutar el robot")
    save_figure(fig, folder, "06_gt_direccion")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for position, phase in enumerate(GT_PHASES, 1):
        stats = [directional_coupling_metrics(item, item["phase"] == phase) for item in items]
        for ax, key in zip(axes, ("gt_mean_mm", "gt_positive_pct")):
            values = np.array([entry[key] for entry in stats])
            values = values[np.isfinite(values)]
            if len(values):
                ax.boxplot([values], positions=[position], widths=0.4, showfliers=False)
                ax.scatter(np.full(len(values), position), values, s=9, alpha=0.4)
    for ax in axes:
        ax.set_xticks([1, 2, 3], GT_PHASES)
        ax.grid(axis="y", alpha=0.25)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_ylabel("Media de g_t por episodio y fase [mm]")
    axes[1].set(ylabel="Pasos con g_t > epsilon [%]", ylim=(-2, 102))
    fig.suptitle(label + " · Fases = tercios temporales del registro")
    save_figure(fig, folder, "07_gt_por_fase")


def motion_metrics(poses, t):
    """Diferencias en intervalos: v en puntos medios; a y jerk sucesivamente.

    Los cuadrados se integran sobre el soporte disponible de cada derivada.
    Para angular se diferencian vectores omega en el mismo marco fijo;
    diferenciar únicamente la norma de omega perdería cambios de dirección.
    """
    dp = np.diff(poses[:, :3], axis=0)
    dr = rotation_vectors(qmul(poses[1:, 3:], qconj(poses[:-1, 3:])))
    lp = float(np.sum(np.linalg.norm(dp, axis=1)))
    lr = float(np.sum(np.linalg.norm(dr, axis=1)))
    direct_p = float(np.linalg.norm(poses[-1, :3] - poses[0, :3]))
    direct_r = float(np.linalg.norm(rotation_vectors(qmul(poses[-1, 3:], qconj(poses[0, 3:])))))
    out = {"path_translation_m": lp, "path_angle_rad": lr,
           "endpoint_displacement_m": direct_p, "endpoint_rotation_rad": direct_r,
           "translation_straightness": direct_p/lp if lp > 1e-12 else math.nan,
           "angle_straightness": direct_r/lr if lr > 1e-12 else math.nan,
           "excess_translation_m": max(0., lp-direct_p),
           "excess_angle_rad": max(0., lr-direct_r)}
    dt = np.diff(t)
    vt = (t[1:]+t[:-1])/2
    at = (vt[1:]+vt[:-1])/2
    adt, jdt = np.diff(vt), np.diff(at)
    for name, increment, length in (("linear", dp, lp), ("angular", dr, lr)):
        v = increment/dt[:, None]
        a = np.diff(v, axis=0)/adt[:, None]
        j = np.diff(a, axis=0)/jdt[:, None]
        unit = "m" if name == "linear" else "rad"
        norm_stats(out, f"{name}_speed", v, dt, f"{unit}_s")
        norm_stats(out, f"{name}_acceleration", a, adt, f"{unit}_s2")
        norm_stats(out, f"{name}_jerk", j, jdt, f"{unit}_s3")
        out[f"{name}_velocity_total_variation_{unit}_s"] = float(np.sum(np.linalg.norm(np.diff(v, axis=0), axis=1))) if len(v) >= 2 else math.nan
        energy = out[f"{name}_jerk_squared_integral"]
        out[f"{name}_dimensionless_jerk_path"] = float(t[-1]**5*energy/length**2) if length > 1e-12 and np.isfinite(energy) else math.nan
    return out


def evaluate_episode(sample, n_experiment, plot_data=None, dt=0.01,
                     action_order="phi_rho", pose_action_alignment="pre",
                     gt_epsilon_m=1e-9):
    """Calcula una vez todas las métricas de un episodio."""
    results = {}
    results["success"] = bool(to_numpy(sample["success"]).item())

    # Error a lo largo de la trayectoria
    trajectory = sample_rows(sample["trajectory"], 7)
    recorded_pose_count = len(trajectory)

    step_reach = int(to_numpy(sample["step_reach"]).item())
    stop = (
        min(step_reach, len(trajectory))
        if step_reach > 0 else len(trajectory)
    )

    if stop < 1 or dt <= 0:
        raise ValueError("Se necesita al menos una pose y dt > 0")

    trajectory = trajectory[:stop]

    ep, er = error(trajectory, sample["tgt_pose"])

    # Error final
    results["end_ep"] = ep[-1]
    results["end_er"] = er[-1]

    # Error mínimo
    results["min_ep"] = np.min(ep)   
    results["min_er"] = np.min(er)    

    # Error máximo
    results["max_ep"] = np.max(ep)   
    results["max_er"] = np.max(er)

    # Se conserva el corte exclusivo trajectory[:step_reach]. Si vale cero,
    # se utiliza la trayectoria disponible en lugar de asumir 899 muestras.
    t = np.arange(len(trajectory)) * dt

    motion = motion_metrics(trajectory, t)
    results.update(motion)

    results.update(
        behavior_metrics(
            trajectory,
            sample["tgt_pose"],
            dt=dt,
            tail_s=2.0,
            tol_p=None,  # Introduce tu tolerancia real en metros.
            tol_r=None,  # Introduce tu tolerancia real en radianes.
            hold_s=0.5,
        )
    )
    
    if stop < 1 or dt <= 0:
        raise ValueError("Se necesita al menos una pose y dt > 0")
    t = np.arange(stop) * dt
    motion = motion_metrics(trajectory[:stop], t)
    results.update(motion)

    results["straightness_p"] = motion["translation_straightness"]
    results["straightness_r"] = motion["angle_straightness"]
    results["distance_travelled"] = motion["path_translation_m"]
    results["rotation_travelled"] = motion["path_angle_rad"]
    results["endpoint_displacement_m"] = motion["endpoint_displacement_m"]
    results["endpoint_rotation_rad"] = motion["endpoint_rotation_rad"]



    actions = None
    gt = None
    if int(n_experiment) >= 3:
        recorded_actions = sample_rows(sample["saved_actions"], 6)
        allowed_counts = (recorded_pose_count, recorded_pose_count - 1) if pose_action_alignment == "pre" else (recorded_pose_count,)
        if len(recorded_actions) not in allowed_counts:
            raise ValueError(
                f"g_t: registro completo con {recorded_pose_count} poses y "
                f"{len(recorded_actions)} acciones. Revisa frecuencia y alineación."
            )
        actions = recorded_actions[:stop]
        if action_order == "rho_phi":
            actions = np.concatenate((actions[:, 3:], actions[:, :3]), axis=1)
        elif action_order != "phi_rho":
            raise ValueError("action_order debe ser phi_rho o rho_phi")
        c_metrics = coupling_metrics(actions)
        gt = directional_coupling_samples(
            trajectory, actions, sample["tgt_pose"], dt,
            pose_action_alignment=pose_action_alignment,
            gt_epsilon_m=gt_epsilon_m,
        )
        results.update(directional_coupling_metrics(gt))

        results["coupling_mean_mm"] = c_metrics["coupling_mean_mm"]
        results["coupling_p95_mm"] = c_metrics["coupling_p95_mm"]
        results["coupling_relative"] = c_metrics["coupling_relative"]
        results["rotation_per_action_mean_deg"] = c_metrics["rotation_per_action_mean_deg"]
        results["rotation_per_action_p95_deg"] = c_metrics["rotation_per_action_p95_deg"]
        results["combined_actions_fraction"] = c_metrics["combined_actions_fraction"]
        results["axis_angle_mean_deg"] = c_metrics["axis_angle_mean_deg"]
    if plot_data is not None:
        plot_data.append({
            "ep": ep, "er": er, "trajectory": trajectory[:stop],
            "target": to_numpy(sample["tgt_pose"]).reshape(7),
            "success": results["success"], "actions": actions, "gt": gt,
        })
    return results


def aggregate_results(episode_results):
    """Calcula las medias entre episodios, después de terminar el bucle."""
    if not episode_results:
        raise ValueError("No hay episodios para evaluar")

    out = {}
    for key, value in episode_results[0].items():
        if isinstance(value, str):  # episode_id identifica la prueba en los CSV.
            continue
        values = np.array([episode[key] for episode in episode_results], dtype=float)
        out[key] = float(np.mean(values))
    return out


def behavior_metrics(poses, target, dt=0.01, tail_s=2.0,
                     tol_p=None, tol_r=None, hold_s=0.5):
    """
    Diagnóstico sobre los últimos tail_s segundos.

    tol_p: tolerancia de posición [m].
    tol_r: tolerancia de orientación [rad].
    hold_s: permanencia continua requerida [s].

    Si el registro es más corto que tail_s, las métricas
    de la ventana final quedan como NaN.
    """
    if dt <= 0 or tail_s <= 0 or hold_s <= 0:
        raise ValueError("dt, tail_s y hold_s deben ser positivos")

    poses = sample_rows(poses, 7)
    target = to_numpy(target).reshape(7)
    t = np.arange(len(poses)) * dt

    ep, er = pose_errors(poses, target)

    # Errores con dirección, expresados en un marco fijo.
    pvec = poses[:, :3] - target[:3]
    rvec = rotation_vectors(
        qmul(poses[:, 3:], qconj(target[3:]))
    )

    complete = bool(t[-1] >= tail_s - 1e-12)
    mask = t >= t[-1] - tail_s - 1e-12
    tw = t[mask]

    out = {
        "recorded_duration_s": float(t[-1]),
        "tail_complete": complete,
        "tail_duration_s": float(tw[-1] - tw[0]),
    }

    for prefix, errors, vectors, unit in (
        ("position", ep, pvec, "m"),
        ("rotation", er, rvec, "rad"),
    ):
        keys = (
            f"{prefix}_tail_mean_{unit}",
            f"{prefix}_tail_slope_{unit}_s",
            f"{prefix}_tail_error_detrended_rms_{unit}",
            f"{prefix}_tail_vector_detrended_rms_{unit}",
            f"{prefix}_tail_motion_rms_{unit}_s",
        )
        out.update(dict.fromkeys(keys, math.nan))

        if not complete or len(tw) < 3:
            continue

        x = tw - tw.mean()
        y = errors[mask]
        v = vectors[mask]

        # Recta ajustada al error escalar.
        slope = float(
            np.dot(x, y - y.mean()) / np.dot(x, x)
        )
        residual = y - y.mean() - slope * x

        # Fluctuaciones del vector de error, retirando su tendencia.
        vector_slope = (
            x[:, None] * (v - v.mean(axis=0))
        ).sum(axis=0) / np.dot(x, x)

        vector_residual = (
            v - v.mean(axis=0)
            - x[:, None] * vector_slope
        )

        # Movimiento realmente ejecutado durante la ventana.
        segment = poses[mask]

        if prefix == "position":
            increments = np.diff(segment[:, :3], axis=0)
        else:
            increments = rotation_vectors(
                qmul(
                    segment[1:, 3:],
                    qconj(segment[:-1, 3:])
                )
            )

        speeds = increments / np.diff(tw)[:, None]

        out[keys[0]] = float(y.mean())
        out[keys[1]] = slope
        out[keys[2]] = float(
            np.sqrt(np.mean(residual**2))
        )

        # El log de rotación puede cambiar de eje cerca de 180°.
        log_valid = (
            prefix == "position"
            or np.max(y) < np.deg2rad(170)
        )
        out[keys[3]] = (
            float(np.sqrt(np.mean(
                np.sum(vector_residual**2, axis=1)
            )))
            if log_valid else math.nan
        )

        out[keys[4]] = float(np.sqrt(np.mean(
            np.sum(speeds**2, axis=1)
        )))

    # Llegada y permanencia: opcionales.
    out.update({
        "first_entry_s": math.nan,
        "longest_inside_s": math.nan,
        "stable_success_observed": math.nan,
        "stable_success_censored": math.nan,
        "stable_confirmation_s": math.nan,
    })

    if tol_p is None and tol_r is None:
        return out

    if (
        tol_p is None or tol_r is None
        or tol_p <= 0 or tol_r <= 0
    ):
        raise ValueError(
            "Introduce ambas tolerancias físicas, positivas"
        )

    # Posición y orientación deben cumplir simultáneamente.
    inside = (ep <= tol_p) & (er <= tol_r)

    changes = np.diff(
        np.r_[False, inside, False].astype(int)
    )
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)

    # Duración entre muestras observadas, sin inventar seguimiento.
    durations = t[ends - 1] - t[starts]
    valid = np.flatnonzero(
        durations >= hold_s - 1e-12
    )

    verified = len(valid) > 0

    # El registro termina dentro de tolerancias,
    # pero antes de completar la permanencia requerida.
    censored = bool(
        not verified
        and inside[-1]
        and len(durations)
        and durations[-1] < hold_s - 1e-12
    )

    out["first_entry_s"] = (
        float(t[starts[0]]) if len(starts) else math.nan
    )
    out["longest_inside_s"] = (
        float(durations.max()) if len(durations) else 0.0
    )
    out["stable_success_observed"] = (
        math.nan if censored else float(verified)
    )
    out["stable_success_censored"] = float(censored)

    if verified:
        start = starts[valid[0]]
        confirmation = np.searchsorted(
            t, t[start] + hold_s - 1e-12
        )
        out["stable_confirmation_s"] = float(t[confirmation])

    return out


def save_results(results, exp_path):
    """Guarda el resumen una sola vez, después de calcular las medias."""
    with open(os.path.join(exp_path, "0_results.pickle"), "wb") as handle:
        pickle.dump(results, handle)


def save_figure(fig, folder, name):
    """PNG para inspección y PDF vectorial para exportar."""
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for extension in ("png", "pdf"):
        fig.savefig(os.path.join(folder, name + "." + extension), dpi=180)
    plt.close(fig)


def temporal_band(ax, series, dt, scale, ylabel):
    """Sin rellenar el final de episodios cortos ni normalizar el tiempo."""
    count = max(map(len, series))
    values = np.full((len(series), count), np.nan)
    for index, row in enumerate(series):
        values[index, :len(row)] = np.asarray(row) * scale
    low, median, high = np.nanpercentile(values, [25, 50, 75], axis=0)
    time = np.arange(count) * dt
    ax.fill_between(time, low, high, alpha=0.25, label="P25–P75 entre episodios")
    ax.plot(time, median, label="Mediana")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    return np.sum(np.isfinite(values), axis=0)


def plot_errors(plot_data, dt, folder, label):
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    counts = temporal_band(axes[0], [p["ep"] for p in plot_data], dt, 1000,
                           "Error de posición [mm]")
    temporal_band(axes[1], [p["er"] for p in plot_data], dt, 180 / np.pi,
                  "Error de orientación [°]")
    axes[2].step(np.arange(len(counts)) * dt, counts, where="post")
    axes[2].set_ylabel("Episodios disponibles")
    axes[2].set_xlabel("Tiempo físico desde el inicio [s]")
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.suptitle(label + " · Errores en la trayectoria completa registrada")
    save_figure(fig, folder, "01_errores_tiempo")


def metric_panels(episode_results, specifications, folder, name, title):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    success = np.array([p["success"] for p in episode_results], dtype=bool)
    for ax, (key, scale, ylabel) in zip(axes.flat, specifications):
        values = np.array([p.get(key, np.nan) for p in episode_results]) * scale
        for position, mask, color in ((1, ~success, "#c55a38"),
                                      (2, success, "#258276")):
            group = values[mask & np.isfinite(values)]
            if len(group):
                ax.boxplot([group], positions=[position], widths=0.4,
                           showfliers=False)
                # Desplazamiento horizontal determinista, sin alterar los valores.
                offsets = np.random.default_rng(14).uniform(-0.12, 0.12, len(group))
                ax.scatter(position + offsets, group, s=10, alpha=0.5, color=color)
        ax.set_xticks([1, 2], ["Fallidos", "Éxitos"])
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        if not np.any(np.isfinite(values)):
            ax.text(0.5, 0.5, "Sin datos definidos", transform=ax.transAxes,
                    ha="center")
    fig.suptitle(title)
    save_figure(fig, folder, name)


def plot_trajectories(plot_data, folder, label, max_episodes=60):
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    indices = np.linspace(0, len(plot_data) - 1,
                          min(max_episodes, len(plot_data)), dtype=int)
    seen = set()
    all_points = []
    for index in indices:
        item = plot_data[index]
        xyz, target = item["trajectory"][:, :3], item["target"][:3]
        status = "Éxito" if item["success"] else "Fallo"
        color = "#258276" if item["success"] else "#c55a38"
        ax.plot(*xyz.T, color=color, alpha=0.45, linewidth=0.8,
                label=status if status not in seen else None)
        seen.add(status)
        ax.scatter(*target, marker="*", color="black", s=30,
                   label="Objetivo" if "target" not in seen else None)
        seen.add("target")
        ax.scatter(*xyz[0], marker="o", color=color, s=8)
        all_points.extend((xyz, target[None, :]))
    # Una misma escala física en los tres ejes.
    points = np.concatenate(all_points)
    center = (points.max(axis=0) + points.min(axis=0)) / 2
    radius = max(float(np.ptp(points, axis=0).max()) / 2, 1e-3)
    for setter, midpoint in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), center):
        setter(midpoint - radius, midpoint + radius)
    ax.set_box_aspect((1, 1, 1))
    ax.set(xlabel="X [m]", ylabel="Y [m]", zlabel="Z [m]")
    ax.legend()
    fig.suptitle(f"{label} · Trayectorias hasta el corte ({len(indices)} episodios)")
    save_figure(fig, folder, "04_trayectorias_3d")


def plot_coupling(plot_data, folder, label):
    actions = [p["actions"] for p in plot_data if p["actions"] is not None]
    if not actions:
        return
    values = coupling_samples(np.concatenate(actions))
    c = values["c"] * 1000
    theta = np.degrees(values["theta"])
    translation = values["translation"] * 1000
    angles = values["axis_angle"]
    # Todas las acciones entran en la ECDF; los scatter usan hasta 20 000 puntos.
    indices = np.linspace(0, len(c) - 1, min(len(c), 20000), dtype=int)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes[0, 0].step(np.sort(c), np.arange(1, len(c) + 1) / len(c), where="post")
    axes[0, 0].set(xlabel="‖V(φ)ρ − ρ‖ [mm]", ylabel="Fracción acumulada de acciones")
    axes[0, 1].scatter(theta[indices], c[indices], s=5, alpha=0.2)
    axes[0, 1].set(xlabel="‖φ‖ [°]", ylabel="‖V(φ)ρ − ρ‖ [mm]")
    valid = indices[np.isfinite(angles[indices])]
    axes[1, 0].scatter(angles[valid], c[valid], s=5, alpha=0.2)
    axes[1, 0].set(xlabel="Ángulo entre ρ y el eje de φ [°; 0–90]",
                   ylabel="‖V(φ)ρ − ρ‖ [mm]")
    axes[1, 1].scatter(translation[indices], theta[indices], s=5, alpha=0.2)
    axes[1, 1].set(xlabel="‖ρ‖ [mm]", ylabel="‖φ‖ [°]")
    for ax in axes.flat:
        ax.grid(alpha=0.25)
    fig.suptitle(label + " · Diferencia geométrica SE(3) frente a T+SO(3)\n"
                 "Acciones agrupadas; no mide la desviación ejecutada por el robot")
    save_figure(fig, folder, "05_acoplamiento_acciones")


def make_plots(episode_results, plot_data, exp_path, dt, label):
    """Se llama UNA vez, cuando ya están cargados todos los episodios."""
    folder = os.path.join(exp_path, "graficas")
    os.makedirs(folder, exist_ok=True)
    plot_errors(plot_data, dt, folder, label)
    success_rate = 100 * np.mean([p["success"] for p in episode_results])
    metric_panels(episode_results, [
        ("end_ep", 1000, "Error final de posición [mm]"),
        ("end_er", 180 / np.pi, "Error final de orientación [°]"),
        ("distance_travelled", 1, "Longitud recorrida [m]"),
        ("rotation_travelled", 180 / np.pi, "Rotación acumulada [°]"),
        ("straightness_p", 1, "Rectitud de traslación"),
        ("straightness_r", 1, "Rectitud angular"),
    ], folder, "02_distribuciones_metricas",
        f"{label} · {len(episode_results)} episodios · Éxito: {success_rate:.1f}%")
    metric_panels(episode_results, [
        ("linear_acceleration_rms_m_s2", 1, "Aceleración lineal RMS [m/s²]"),
        ("linear_jerk_squared_integral", 1, "Integral de jerk lineal² [m²/s⁵]"),
        ("linear_dimensionless_jerk_path", 1, "Jerk lineal adimensional"),
        ("angular_acceleration_rms_rad_s2", 1, "Aceleración angular RMS [rad/s²]"),
        ("angular_jerk_squared_integral", 1, "Integral de jerk angular² [rad²/s⁵]"),
        ("angular_dimensionless_jerk_path", 1, "Jerk angular adimensional"),
    ], folder, "03_suavidad_episodios", label + " · Suavidad por episodio hasta el corte")
    plot_trajectories(plot_data, folder, label)
    plot_coupling(plot_data, folder, label)
    plot_directional_coupling(plot_data, folder, label)
    return folder


def main():
    # Configuración e inicialización: se ejecutan una sola vez.
    n_experiment = "11"
    representation = "T+SO3"
    dt = 0.01
    action_order = "phi_rho"  # O "rho_phi"; acciones ya escaladas a radianes/metros.
    # IMPORTANTE: "pre" si trajectory[i] es ANTES de saved_actions[i].
    # "post" si cada pose se registra DESPUÉS de la acción del mismo índice.
    # Se requiere igual frecuencia de registro de poses y acciones.
    pose_action_alignment = "pre"
    gt_epsilon_m = 1e-9  # Banda de igualdad numérica; no tolerancia de éxito.
    # saved_actions debe contener los incrementos LOCALES físicos usados
    # por el decoder (tras escalado y cualquier compensación, sin normalizar).
    # Con un intercambio compensado, g_t corresponde a la acción compensada.
    exp_path = (
        "/workspace/isaaclab/source/isaaclab_tasks/isaaclab_tasks/"
        "manager_based/aurova_reinforcement_learning/rl_manipulation/exp"
        + n_experiment + "/" + representation
    )

    experiments = sorted(
        filename for filename in os.listdir(exp_path)
        if filename.endswith(".pickle") and filename != "0_results.pickle"
    )
    episode_results = []
    plot_data = []

    # Dentro del bucle: cargar y evaluar el episodio actual.
    for sample_name in experiments:
        with open(os.path.join(exp_path, sample_name), "rb") as data:
            sample = pickle.load(data)

        try:
            results = evaluate_episode(
                sample, n_experiment, plot_data, dt, action_order,
                pose_action_alignment=pose_action_alignment,
                gt_epsilon_m=gt_epsilon_m,
            )
        except (ValueError, KeyError) as exc:
            raise ValueError(f"{sample_name}: {exc}") from exc
        results = {"episode_id": sample_name, **results}
        episode_results.append(results)

    # Fuera del bucle: promediar, mostrar y guardar una sola vez.
    my_results = aggregate_results(episode_results)
    for key, value in my_results.items():
        print(key, ": ", value)

    save_results(my_results, exp_path)
    save_gt_outputs(episode_results, plot_data, exp_path, {
        "action_order": action_order, "pose_action_alignment": pose_action_alignment,
        "gt_epsilon_m": gt_epsilon_m, "action_frame": "local",
    })
    print("CSV guardados: metricas_por_episodio.csv, gt_por_paso.csv, gt_por_fase.csv")
    folder = make_plots(episode_results, plot_data, exp_path, dt,
                        f"Experimento {n_experiment} · {representation}")
    print("Gráficas guardadas en:", folder)
    return my_results


if __name__ == "__main__":
    main()