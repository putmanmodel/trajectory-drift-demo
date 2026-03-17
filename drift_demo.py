import csv
import math
import os
from pathlib import Path

MPL_CONFIG_DIR = Path(".mplconfig")
MPL_CONFIG_DIR.mkdir(exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(MPL_CONFIG_DIR.resolve())
CACHE_DIR = Path(".cache")
CACHE_DIR.mkdir(exist_ok=True)
os.environ["XDG_CACHE_HOME"] = str(CACHE_DIR.resolve())

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from metrics import cosine_similarity, cross_tier_divergence, update_magnitude
from model import step_tiers


OUTPUT_DIR = Path("outputs")
TRACE_PATH = OUTPUT_DIR / "trace.csv"
PLOT_PATH = OUTPUT_DIR / "drift_plot.png"


def build_scripted_sequence():
    sequence = []

    stable_inputs = [(1.0, 0.0)] * 5
    gradual_shift_inputs = [
        (0.9, 0.2),
        (0.75, 0.45),
        (0.55, 0.7),
        (0.35, 0.9),
        (0.15, 1.0),
    ]
    contradiction_inputs = [
        (-1.1, -0.8),
        (-1.0, -1.0),
        (-0.85, -1.15),
    ]
    recovery_inputs = [
        (-0.3, -0.2),
        (0.15, 0.2),
        (0.45, 0.55),
        (0.7, 0.8),
        (0.9, 0.95),
    ]

    for phase, inputs in [
        ("stable", stable_inputs),
        ("gradual_shift", gradual_shift_inputs),
        ("contradiction", contradiction_inputs),
        ("recovery", recovery_inputs),
    ]:
        for input_vector in inputs:
            sequence.append((phase, input_vector))

    return sequence


def format_value(value):
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    return f"{value:.4f}"


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    scripted_sequence = build_scripted_sequence()
    m_state = (0.0, 0.0)
    u_state = (0.0, 0.0)
    a_state = (0.0, 0.0)
    previous_delta_u = None
    rows = []

    for t, (phase, input_vector) in enumerate(scripted_sequence):
        previous_u = u_state
        m_state, u_state, a_state = step_tiers(m_state, u_state, a_state, input_vector)
        delta_u = (u_state[0] - previous_u[0], u_state[1] - previous_u[1])

        magnitude = update_magnitude(delta_u)
        divergence = cross_tier_divergence(u_state, a_state)
        direction = (
            math.nan
            if previous_delta_u is None
            else cosine_similarity(delta_u, previous_delta_u)
        )

        rows.append(
            {
                "t": t,
                "phase": phase,
                "input_x": input_vector[0],
                "input_y": input_vector[1],
                "m_x": m_state[0],
                "m_y": m_state[1],
                "u_x": u_state[0],
                "u_y": u_state[1],
                "a_x": a_state[0],
                "a_y": a_state[1],
                "delta_u_x": delta_u[0],
                "delta_u_y": delta_u[1],
                "update_magnitude": magnitude,
                "cross_tier_divergence": divergence,
                "directional_break": direction,
            }
        )
        previous_delta_u = delta_u

    write_trace(rows)
    save_plot(rows)
    print_summary(rows)


def write_trace(rows):
    fieldnames = [
        "t",
        "phase",
        "input_x",
        "input_y",
        "m_x",
        "m_y",
        "u_x",
        "u_y",
        "a_x",
        "a_y",
        "delta_u_x",
        "delta_u_y",
        "update_magnitude",
        "cross_tier_divergence",
        "directional_break",
    ]

    with TRACE_PATH.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_plot(rows):
    t_values = [row["t"] for row in rows]
    update_values = [row["update_magnitude"] for row in rows]
    divergence_values = [row["cross_tier_divergence"] for row in rows]
    direction_values = [row["directional_break"] for row in rows]

    plt.figure(figsize=(8, 4.5))
    plt.plot(
        t_values,
        update_values,
        label="update strength",
        linewidth=2.0,
        marker="o",
        markersize=4,
    )
    plt.plot(
        t_values,
        divergence_values,
        label="tier misalignment",
        linewidth=2.0,
        marker="s",
        markersize=4,
    )
    plt.plot(
        t_values,
        direction_values,
        label="trajectory break",
        linewidth=2.0,
        marker="^",
        markersize=4,
    )
    plt.axvline(10, color="0.5", linestyle="--", linewidth=1.0)
    plt.axvline(13, color="0.5", linestyle="--", linewidth=1.0)
    plt.text(10.15, 0.78, "contradiction begins", fontsize=9)
    plt.text(13.15, -0.72, "strongest directional break", fontsize=9)
    plt.xlabel("timestep")
    plt.ylabel("metric value")
    plt.title("Trajectory-Based Drift Metrics")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    plt.close()


def print_summary(rows):
    print("Deterministic drift demo")
    print(f"timesteps: {len(rows)}")
    print(f"trace: {TRACE_PATH}")
    print(f"plot: {PLOT_PATH}")
    print()

    for row in rows:
        print(
            "t={t:02d} phase={phase:<14} "
            "update={update} divergence={divergence} directional_break={direction}".format(
                t=row["t"],
                phase=row["phase"],
                update=format_value(row["update_magnitude"]),
                divergence=format_value(row["cross_tier_divergence"]),
                direction=format_value(row["directional_break"]),
            )
        )

    contradiction_rows = [row for row in rows if row["phase"] == "contradiction"]
    peak_divergence = max(rows, key=lambda row: row["cross_tier_divergence"])
    strongest_break = min(
        (row for row in rows if not math.isnan(row["directional_break"])),
        key=lambda row: row["directional_break"],
    )

    print()
    print(
        "contradiction window: t={start}..{end}".format(
            start=contradiction_rows[0]["t"],
            end=contradiction_rows[-1]["t"],
        )
    )
    print(
        "peak divergence: t={t} value={value}".format(
            t=peak_divergence["t"],
            value=format_value(peak_divergence["cross_tier_divergence"]),
        )
    )
    print(
        "strongest directional break: t={t} value={value}".format(
            t=strongest_break["t"],
            value=format_value(strongest_break["directional_break"]),
        )
    )


if __name__ == "__main__":
    main()
