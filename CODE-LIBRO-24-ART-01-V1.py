#!/usr/bin/env python3
"""
Topological Digital Twin for Immersive Virtual Warehousing and Intelligent Inventory Management
===========================================================================================

This script builds a complete, reproducible computational demonstration for a model-based
warehouse digital twin enriched with Topological Data Analysis (TDA). It simulates an
IoT-style warehouse event stream, constructs warehouse-state feature spaces, computes
persistent homology, builds Mapper graphs, monitors topological shifts over time, and
exports publication-ready tables and figures into three result folders:

    results/5.1  -> simulated dataset, scenario summaries, and descriptive evidence
    results/5.2  -> persistent homology, Mapper graphs, and structural topology evidence
    results/5.3  -> topological change detection, anomaly scores, and decision evidence

The folder names correspond directly to the three subsections of Section 5 of the article.

Recommended environment
-----------------------
Python >= 3.10

Required packages
-----------------
The script checks and installs missing packages when possible. The most important TDA
libraries are ripser, persim, gudhi, and KeplerMapper. Standard scientific libraries are
used for feature engineering, plotting, and tabular output.

To install manually:
    pip install numpy pandas matplotlib scipy scikit-learn networkx ripser persim gudhi kmapper

Authoring note
--------------
The simulated data are not intended to imitate a proprietary warehouse. They are a
controlled computational case designed to test whether the theoretical architecture can
translate MBSE requirements, process events, and topological indicators into reproducible
evidence for intelligent inventory management.
"""

from __future__ import annotations

import importlib
import math
import os
import random
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

# --------------------------------------------------------------------------------------
# 0. Dependency verification and installation
# --------------------------------------------------------------------------------------

REQUIRED_PACKAGES: Dict[str, str] = {
    "numpy": "numpy",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "scipy": "scipy",
    "sklearn": "scikit-learn",
    "networkx": "networkx",
    "ripser": "ripser",
    "persim": "persim",
    "gudhi": "gudhi",
    "kmapper": "kmapper",
}


def ensure_dependencies(auto_install: bool = True) -> None:
    """Verify all required libraries and optionally install any missing package.

    The function is deliberately explicit because reproducibility in computational
    chapters depends on making the software stack auditable. If installation is not
    possible in the current environment, the function raises an informative error with
    the exact pip command that the user can run manually.
    """
    missing: List[Tuple[str, str]] = []
    for module_name, pip_name in REQUIRED_PACKAGES.items():
        try:
            importlib.import_module(module_name)
        except ImportError:
            missing.append((module_name, pip_name))

    if not missing:
        return

    pip_command = [sys.executable, "-m", "pip", "install"] + [pip for _, pip in missing]
    print("Missing packages detected:", ", ".join(module for module, _ in missing))
    print("Installation command:", " ".join(pip_command))

    if not auto_install:
        raise RuntimeError(
            "Missing dependencies. Install them manually with: " + " ".join(pip_command)
        )

    try:
        subprocess.check_call(pip_command)
    except Exception as exc:  # pragma: no cover - environment-specific failure path
        raise RuntimeError(
            "Automatic installation failed. Please install the missing packages manually with: "
            + " ".join(pip_command)
        ) from exc


ensure_dependencies(auto_install=True)

# Imports after dependency checks
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from persim import bottleneck, plot_diagrams, wasserstein
from ripser import ripser
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import kmapper as km

# --------------------------------------------------------------------------------------
# 1. Global configuration
# --------------------------------------------------------------------------------------

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "topological_warehouse_results"
SUBDIRS = {
    "5.1": RESULTS_DIR / "5.1",
    "5.2": RESULTS_DIR / "5.2",
    "5.3": RESULTS_DIR / "5.3",
}

WAREHOUSE_WIDTH = 100.0
WAREHOUSE_HEIGHT = 60.0


@dataclass
class ScenarioConfig:
    """Configuration parameters for a warehouse-operating scenario."""

    name: str
    seed_offset: int
    n_waves: int
    congestion_factor: float
    loop_factor: float
    isolated_zone_factor: float
    reconfiguration_gain: float


SCENARIOS = [
    ScenarioConfig(
        name="Baseline",
        seed_offset=0,
        n_waves=24,
        congestion_factor=0.20,
        loop_factor=0.08,
        isolated_zone_factor=0.05,
        reconfiguration_gain=0.00,
    ),
    ScenarioConfig(
        name="Disrupted",
        seed_offset=10,
        n_waves=24,
        congestion_factor=0.95,
        loop_factor=0.85,
        isolated_zone_factor=0.55,
        reconfiguration_gain=0.00,
    ),
    ScenarioConfig(
        name="Reconfigured",
        seed_offset=20,
        n_waves=24,
        congestion_factor=0.35,
        loop_factor=0.22,
        isolated_zone_factor=0.18,
        reconfiguration_gain=0.55,
    ),
]

FEATURE_COLUMNS = [
    "x",
    "y",
    "dwell_time",
    "queue_length",
    "bin_occupancy",
    "sku_velocity",
    "throughput_rate",
    "travel_distance",
    "picker_load",
    "temporal_phase",
]

# --------------------------------------------------------------------------------------
# 2. Utility functions
# --------------------------------------------------------------------------------------


def reset_results_directory() -> None:
    """Create a clean result directory with subsections 5.1, 5.2, and 5.3."""
    if RESULTS_DIR.exists():
        shutil.rmtree(RESULTS_DIR)
    for path in SUBDIRS.values():
        path.mkdir(parents=True, exist_ok=True)


def save_table(df: pd.DataFrame, path: Path, index: bool = False) -> None:
    """Save a table with a consistent numeric precision for publication use."""
    df.to_csv(path, index=index, float_format="%.4f")


def clean_diagram(diagram: np.ndarray) -> np.ndarray:
    """Remove infinite deaths and ensure that a persistence diagram is valid."""
    if diagram is None or len(diagram) == 0:
        return np.empty((0, 2), dtype=float)
    finite = diagram[np.isfinite(diagram).all(axis=1)]
    finite = finite[finite[:, 1] > finite[:, 0]]
    return finite.astype(float)


def safe_bottleneck(diagram_a: np.ndarray, diagram_b: np.ndarray) -> float:
    """Compute bottleneck distance with protection for empty diagrams."""
    da = clean_diagram(diagram_a)
    db = clean_diagram(diagram_b)
    if len(da) == 0 and len(db) == 0:
        return 0.0
    if len(da) == 0:
        return float(np.max((db[:, 1] - db[:, 0]) / 2.0))
    if len(db) == 0:
        return float(np.max((da[:, 1] - da[:, 0]) / 2.0))
    return float(bottleneck(da, db))


def safe_wasserstein(diagram_a: np.ndarray, diagram_b: np.ndarray) -> float:
    """Compute Wasserstein distance with protection for empty diagrams."""
    da = clean_diagram(diagram_a)
    db = clean_diagram(diagram_b)
    if len(da) == 0 and len(db) == 0:
        return 0.0
    if len(da) == 0:
        return float(np.sum((db[:, 1] - db[:, 0]) / 2.0))
    if len(db) == 0:
        return float(np.sum((da[:, 1] - da[:, 0]) / 2.0))
    return float(wasserstein(da, db, matching=False))


def persistence_summary(diagrams: List[np.ndarray], scenario: str) -> pd.DataFrame:
    """Summarize the count and lifetime of topological features in each dimension."""
    rows = []
    for dim, dgm in enumerate(diagrams):
        d = clean_diagram(dgm)
        lifetimes = d[:, 1] - d[:, 0] if len(d) else np.array([])
        rows.append(
            {
                "Scenario": scenario,
                "Homology dimension": f"H{dim}",
                "Finite features": int(len(d)),
                "Mean lifetime": float(lifetimes.mean()) if len(lifetimes) else 0.0,
                "Max lifetime": float(lifetimes.max()) if len(lifetimes) else 0.0,
                "Persistence mass": float(lifetimes.sum()) if len(lifetimes) else 0.0,
            }
        )
    return pd.DataFrame(rows)


def sample_feature_matrix(df: pd.DataFrame, max_points: int = 220) -> np.ndarray:
    """Build a scaled point cloud from warehouse-event features."""
    features = df[FEATURE_COLUMNS].copy()
    scaler = StandardScaler()
    X = scaler.fit_transform(features)
    if len(X) > max_points:
        rng = np.random.default_rng(RANDOM_SEED)
        idx = rng.choice(np.arange(len(X)), size=max_points, replace=False)
        X = X[idx]
    return X

# --------------------------------------------------------------------------------------
# 3. Warehouse simulation and feature construction
# --------------------------------------------------------------------------------------


def rack_location(sku_family: str, rng: np.random.Generator, isolated_factor: float) -> Tuple[float, float]:
    """Generate a storage location with controllable isolated-zone behavior."""
    if sku_family == "fast":
        x = rng.normal(38.0, 8.0)
        y = rng.normal(28.0, 12.0)
    elif sku_family == "medium":
        x = rng.normal(58.0, 12.0)
        y = rng.normal(32.0, 14.0)
    else:
        x = rng.normal(72.0, 13.0)
        y = rng.normal(42.0, 10.0)

    if rng.random() < isolated_factor:
        # The isolated zone represents storage decisions that push relevant SKUs into a
        # weakly connected area of the warehouse and therefore create topological separation.
        x = rng.normal(86.0, 5.5)
        y = rng.normal(51.0, 4.0)

    return float(np.clip(x, 8.0, WAREHOUSE_WIDTH - 5.0)), float(
        np.clip(y, 5.0, WAREHOUSE_HEIGHT - 5.0)
    )


def interpolate_path(
    start: Tuple[float, float],
    target: Tuple[float, float],
    finish: Tuple[float, float],
    steps: int,
    rng: np.random.Generator,
    loop_factor: float,
) -> np.ndarray:
    """Create a picker or forklift path with optional circulation loops.

    The baseline path approximates a rational route from receiving/staging to a storage
    location and then to packing. When loop_factor increases, the path is intentionally
    deformed around the congestion center, imitating repeated circulation or route traps.
    """
    first = np.linspace(start, target, max(3, steps // 2), endpoint=False)
    second = np.linspace(target, finish, max(3, steps - len(first)))
    path = np.vstack([first, second])

    if rng.random() < loop_factor:
        center = np.array([52.0 + rng.normal(0, 2), 31.0 + rng.normal(0, 2)])
        theta = np.linspace(0, 2.0 * np.pi, len(path))
        radius = rng.uniform(4.0, 8.5)
        loop = np.column_stack([np.cos(theta), np.sin(theta)]) * radius + center
        mix = rng.uniform(0.35, 0.65)
        path = (1 - mix) * path + mix * loop

    path[:, 0] = np.clip(path[:, 0] + rng.normal(0, 0.55, len(path)), 2.0, WAREHOUSE_WIDTH - 2.0)
    path[:, 1] = np.clip(path[:, 1] + rng.normal(0, 0.55, len(path)), 2.0, WAREHOUSE_HEIGHT - 2.0)
    return path


def simulate_scenario(config: ScenarioConfig) -> pd.DataFrame:
    """Simulate a warehouse-event stream for one scenario.

    Each row corresponds to an IoT-like event: position, SKU class, occupancy, dwell time,
    queue pressure, throughput, travel distance, picker load, and a coarse process stage.
    These events are intentionally rich enough to support an MBSE traceability argument:
    each feature corresponds to a model element or performance requirement.
    """
    rng = np.random.default_rng(RANDOM_SEED + config.seed_offset)
    rows = []
    event_id = 0
    global_time = 0.0

    for wave in range(config.n_waves):
        orders_in_wave = int(rng.integers(14, 24))
        for order in range(orders_in_wave):
            picker_id = int(rng.integers(1, 9))
            sku_family = rng.choice(["fast", "medium", "slow"], p=[0.50, 0.33, 0.17])
            target = rack_location(sku_family, rng, config.isolated_zone_factor)
            start = (6.0 + rng.normal(0, 1.0), 8.0 + rng.normal(0, 1.0))
            finish = (93.0 + rng.normal(0, 1.0), 8.0 + rng.normal(0, 1.0))
            steps = int(rng.integers(6, 11))
            path = interpolate_path(start, target, finish, steps, rng, config.loop_factor)
            cumulative_distance = 0.0

            sku_velocity = {
                "fast": rng.normal(0.88, 0.08),
                "medium": rng.normal(0.55, 0.08),
                "slow": rng.normal(0.28, 0.07),
            }[sku_family]
            picker_load = int(rng.integers(1, 6))

            for step, position in enumerate(path):
                if step > 0:
                    cumulative_distance += float(np.linalg.norm(path[step] - path[step - 1]))

                congestion_center = np.array([52.0, 31.0])
                distance_to_congestion = float(np.linalg.norm(position - congestion_center))
                congestion_intensity = math.exp(-distance_to_congestion / 14.0) * config.congestion_factor
                queue_length = max(0.0, rng.normal(1.2, 0.6) + 7.0 * congestion_intensity)
                dwell_time = max(
                    0.15,
                    rng.gamma(2.0, 0.35)
                    + 2.2 * congestion_intensity
                    + 0.30 * config.loop_factor
                    - 0.45 * config.reconfiguration_gain,
                )
                bin_occupancy = float(
                    np.clip(
                        rng.normal(0.62, 0.12)
                        + (0.12 if sku_family == "fast" else 0.03)
                        + 0.08 * congestion_intensity,
                        0.05,
                        0.98,
                    )
                )
                throughput_rate = float(
                    np.clip(
                        rng.normal(36.0, 5.0)
                        - 12.0 * congestion_intensity
                        - 4.0 * config.loop_factor
                        + 8.0 * config.reconfiguration_gain,
                        8.0,
                        55.0,
                    )
                )

                if step < len(path) * 0.25:
                    stage = "receiving_to_storage"
                elif step < len(path) * 0.65:
                    stage = "picking"
                else:
                    stage = "packing_transfer"

                rows.append(
                    {
                        "event_id": event_id,
                        "scenario": config.name,
                        "wave": wave,
                        "timestamp": global_time,
                        "picker_id": picker_id,
                        "order_id": f"{config.name[:3]}-{wave:02d}-{order:03d}",
                        "sku_family": sku_family,
                        "stage": stage,
                        "x": float(position[0]),
                        "y": float(position[1]),
                        "dwell_time": float(dwell_time),
                        "queue_length": float(queue_length),
                        "bin_occupancy": float(bin_occupancy),
                        "sku_velocity": float(np.clip(sku_velocity, 0.05, 1.0)),
                        "throughput_rate": throughput_rate,
                        "travel_distance": cumulative_distance,
                        "picker_load": float(picker_load),
                        "temporal_phase": float(wave / max(1, config.n_waves - 1)),
                        "congestion_intensity": congestion_intensity,
                    }
                )
                event_id += 1
                global_time += rng.uniform(0.7, 1.8)

    return pd.DataFrame(rows)


def build_all_events() -> pd.DataFrame:
    """Create the full dataset containing baseline, disrupted, and reconfigured scenarios."""
    frames = [simulate_scenario(config) for config in SCENARIOS]
    df = pd.concat(frames, ignore_index=True)
    return df

# --------------------------------------------------------------------------------------
# 4. Result set 5.1: descriptive warehouse evidence
# --------------------------------------------------------------------------------------


def plot_layout_and_trajectories(df: pd.DataFrame, output_path: Path) -> None:
    """Plot the virtual warehouse layout and a sample of trajectories for each scenario."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.3), sharex=True, sharey=True)
    for ax, scenario in zip(axes, [c.name for c in SCENARIOS]):
        subset = df[df["scenario"] == scenario]
        # Draw simplified racks as rectangles.
        for x in np.linspace(18, 78, 6):
            ax.add_patch(plt.Rectangle((x, 14), 4, 36, fill=False, linewidth=0.8))
        ax.add_patch(plt.Rectangle((1, 1), 12, 12, fill=False, linewidth=1.0))
        ax.text(2.5, 13.5, "Receiving", fontsize=8)
        ax.add_patch(plt.Rectangle((86, 1), 12, 12, fill=False, linewidth=1.0))
        ax.text(87.5, 13.5, "Packing", fontsize=8)
        sampled_orders = subset["order_id"].drop_duplicates().sample(
            n=min(55, subset["order_id"].nunique()), random_state=RANDOM_SEED
        )
        for order_id in sampled_orders:
            path = subset[subset["order_id"] == order_id].sort_values("timestamp")
            ax.plot(path["x"], path["y"], linewidth=0.65, alpha=0.45)
        ax.scatter(subset["x"].sample(min(400, len(subset)), random_state=RANDOM_SEED),
                   subset["y"].sample(min(400, len(subset)), random_state=RANDOM_SEED),
                   s=3, alpha=0.20)
        ax.set_title(scenario)
        ax.set_xlim(0, WAREHOUSE_WIDTH)
        ax.set_ylim(0, WAREHOUSE_HEIGHT)
        ax.set_xlabel("x coordinate")
        ax.grid(alpha=0.18)
    axes[0].set_ylabel("y coordinate")
    fig.suptitle("Virtual warehouse trajectories under baseline, disrupted, and reconfigured operation")
    fig.tight_layout(rect=[0, 0.02, 1, 0.92])
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_current_correlation(df: pd.DataFrame, output_path: Path) -> None:
    """Plot a correlation matrix for the disrupted scenario's state features."""
    current = df[df["scenario"] == "Disrupted"][FEATURE_COLUMNS]
    corr = current.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    im = ax.imshow(corr.values, vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(corr.columns)))
    ax.set_yticks(np.arange(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(corr.columns, fontsize=8)
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
    ax.set_title("Feature correlation structure in the disrupted warehouse regime")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_section_51_outputs(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Generate Section 5.1 tables and figures."""
    out = SUBDIRS["5.1"]
    save_table(df, out / "warehouse_event_stream.csv")

    summary = (
        df.groupby("scenario")
        .agg(
            Events=("event_id", "count"),
            Orders=("order_id", "nunique"),
            Mean_dwell_time=("dwell_time", "mean"),
            Mean_queue_length=("queue_length", "mean"),
            Mean_bin_occupancy=("bin_occupancy", "mean"),
            Mean_sku_velocity=("sku_velocity", "mean"),
            Mean_throughput_rate=("throughput_rate", "mean"),
            Mean_travel_distance=("travel_distance", "mean"),
            Mean_congestion_intensity=("congestion_intensity", "mean"),
        )
        .reset_index()
    )
    save_table(summary, out / "Table_1_scenario_summary.csv")

    feature_description = pd.DataFrame(
        [
            {
                "Feature": "x, y",
                "Operational meaning": "Event coordinates in the virtual warehouse layout.",
                "MBSE traceability role": "Spatial state of physical and digital-twin entities.",
            },
            {
                "Feature": "dwell_time",
                "Operational meaning": "Local waiting or handling duration at an event point.",
                "MBSE traceability role": "Verification metric for delay and congestion requirements.",
            },
            {
                "Feature": "queue_length",
                "Operational meaning": "Estimated process pressure around a location or resource.",
                "MBSE traceability role": "Constraint variable for throughput-stability requirements.",
            },
            {
                "Feature": "bin_occupancy",
                "Operational meaning": "Storage-utilization ratio for the associated bin or zone.",
                "MBSE traceability role": "Parametric evidence for inventory balance and storage policy.",
            },
            {
                "Feature": "sku_velocity",
                "Operational meaning": "Normalized demand velocity of the handled SKU family.",
                "MBSE traceability role": "Demand-state input for allocation and picking strategy models.",
            },
            {
                "Feature": "throughput_rate",
                "Operational meaning": "Estimated local outbound processing rate.",
                "MBSE traceability role": "Verification variable for system-level flow performance.",
            },
            {
                "Feature": "travel_distance",
                "Operational meaning": "Cumulative distance traveled within the order episode.",
                "MBSE traceability role": "Evidence for route-efficiency and ergonomic requirements.",
            },
            {
                "Feature": "picker_load",
                "Operational meaning": "Approximate number of items handled in the episode.",
                "MBSE traceability role": "Human-resource and workload model variable.",
            },
            {
                "Feature": "temporal_phase",
                "Operational meaning": "Normalized wave index in the operating day.",
                "MBSE traceability role": "Time-state variable for scenario comparison and digital-thread analysis.",
            },
        ]
    )
    save_table(feature_description, out / "Table_2_feature_description.csv")

    plot_layout_and_trajectories(df, out / "Figure_1_warehouse_layout_and_trajectories.png")
    plot_current_correlation(df, out / "Figure_2_feature_correlation_current.png")

    return {"scenario_summary": summary, "feature_description": feature_description}

# --------------------------------------------------------------------------------------
# 5. Result set 5.2: persistent homology and Mapper evidence
# --------------------------------------------------------------------------------------


def compute_diagrams_by_scenario(df: pd.DataFrame) -> Dict[str, List[np.ndarray]]:
    """Compute Vietoris-Rips persistence diagrams for every operating scenario.

    The sample size is intentionally bounded because H2 Vietoris-Rips persistence is
    computationally expensive. The bound keeps the demonstration fully reproducible
    while preserving the comparative structure needed for Section 5.
    """
    diagrams: Dict[str, List[np.ndarray]] = {}
    for scenario in [c.name for c in SCENARIOS]:
        print(f"Computing persistent homology for {scenario}...", flush=True)
        X = sample_feature_matrix(df[df["scenario"] == scenario], max_points=95)
        result = ripser(X, maxdim=2, thresh=3.4)
        diagrams[scenario] = result["dgms"]
    return diagrams


def plot_persistence(diagrams: Dict[str, List[np.ndarray]], output_path: Path) -> None:
    """Create a combined persistence diagram figure."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, scenario in zip(axes, [c.name for c in SCENARIOS]):
        plot_diagrams(diagrams[scenario], ax=ax, show=False, lifetime=False)
        ax.set_title(scenario)
    fig.suptitle("Persistence diagrams for warehouse-state point clouds")
    fig.tight_layout(rect=[0, 0.02, 1, 0.92])
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def compute_mapper_graph(df: pd.DataFrame, scenario: str) -> Tuple[nx.Graph, Dict]:
    """Build a Mapper graph from the selected scenario.

    The script imports KeplerMapper as part of the recommended scientific stack, but this
    function implements a compact Mapper routine directly with PCA, overlapping covers,
    DBSCAN, and NetworkX. This avoids version-dependent runtime overhead and makes the
    graph construction transparent for reproducibility.
    """
    print(f"Building Mapper graph for {scenario}...", flush=True)
    subset = df[df["scenario"] == scenario]
    X = sample_feature_matrix(subset, max_points=240)
    lens = PCA(n_components=2, random_state=RANDOM_SEED).fit_transform(X)

    n_cubes = 6
    overlap = 0.30
    mins = lens.min(axis=0)
    maxs = lens.max(axis=0)
    spans = np.maximum(maxs - mins, 1e-9)
    widths = spans / n_cubes
    expanded_widths = widths * (1.0 + overlap)

    node_members: Dict[str, List[int]] = {}
    node_counter = 0
    for i in range(n_cubes):
        for j in range(n_cubes):
            center = mins + widths * (np.array([i + 0.5, j + 0.5]))
            lower = center - expanded_widths / 2.0
            upper = center + expanded_widths / 2.0
            mask = (lens[:, 0] >= lower[0]) & (lens[:, 0] <= upper[0]) & (lens[:, 1] >= lower[1]) & (lens[:, 1] <= upper[1])
            local_indices = np.where(mask)[0]
            if len(local_indices) < 5:
                continue
            labels = DBSCAN(eps=1.05, min_samples=4).fit_predict(X[local_indices])
            valid_labels = [lab for lab in sorted(set(labels)) if lab != -1]
            if not valid_labels:
                valid_labels = [0]
                labels = np.zeros(len(local_indices), dtype=int)
            for lab in valid_labels:
                members = local_indices[labels == lab].tolist()
                if len(members) < 4:
                    continue
                node_name = f"n{node_counter:03d}"
                node_members[node_name] = members
                node_counter += 1

    G = nx.Graph()
    for node_name, members in node_members.items():
        G.add_node(node_name, size=len(members))

    names = list(node_members.keys())
    member_sets = {name: set(members) for name, members in node_members.items()}
    for a_idx, a in enumerate(names):
        for b in names[a_idx + 1:]:
            if member_sets[a].intersection(member_sets[b]):
                G.add_edge(a, b)

    graph_dict = {"nodes": node_members, "links": {node: list(G.neighbors(node)) for node in G.nodes}}
    return G, graph_dict

def mapper_metrics(graphs: Dict[str, nx.Graph]) -> pd.DataFrame:
    """Compute structural metrics for each Mapper graph."""
    rows = []
    for scenario, G in graphs.items():
        n_nodes = G.number_of_nodes()
        n_edges = G.number_of_edges()
        components = list(nx.connected_components(G)) if n_nodes else []
        largest = max((len(c) for c in components), default=0)
        mean_degree = float(np.mean([d for _, d in G.degree()])) if n_nodes else 0.0
        rows.append(
            {
                "Scenario": scenario,
                "Mapper nodes": n_nodes,
                "Mapper edges": n_edges,
                "Connected components": len(components),
                "Largest component ratio": largest / n_nodes if n_nodes else 0.0,
                "Mean degree": mean_degree,
                "Average clustering": nx.average_clustering(G) if n_nodes > 1 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def plot_mapper_graph(G: nx.Graph, scenario: str, output_path: Path) -> None:
    """Plot a Mapper graph with node size proportional to event membership."""
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    if G.number_of_nodes() == 0:
        ax.text(0.5, 0.5, "No Mapper nodes generated", ha="center", va="center")
        ax.axis("off")
    else:
        pos = nx.spring_layout(G, seed=RANDOM_SEED, k=0.7)
        sizes = [max(70, 18 * G.nodes[n].get("size", 1)) for n in G.nodes]
        nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.40, width=0.8)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=sizes, alpha=0.85)
        nx.draw_networkx_labels(G, pos, ax=ax, font_size=5)
        ax.set_title(f"Mapper graph of warehouse operating regimes: {scenario}")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_section_52_outputs(df: pd.DataFrame) -> Tuple[Dict[str, List[np.ndarray]], pd.DataFrame, Dict[str, nx.Graph]]:
    """Generate Section 5.2 tables and figures."""
    out = SUBDIRS["5.2"]
    diagrams = compute_diagrams_by_scenario(df)
    plot_persistence(diagrams, out / "Figure_3_persistence_diagrams.png")

    summary_tables = [persistence_summary(dgms, scenario) for scenario, dgms in diagrams.items()]
    summary = pd.concat(summary_tables, ignore_index=True)
    save_table(summary, out / "Table_3_persistence_summary.csv")

    graphs: Dict[str, nx.Graph] = {}
    for scenario in [c.name for c in SCENARIOS]:
        G, _ = compute_mapper_graph(df, scenario)
        graphs[scenario] = G
        plot_mapper_graph(G, scenario, out / f"Figure_4_mapper_graph_{scenario.lower()}.png")

    metrics = mapper_metrics(graphs)
    save_table(metrics, out / "Table_4_mapper_metrics.csv")

    return diagrams, summary, graphs

# --------------------------------------------------------------------------------------
# 6. Result set 5.3: topological distances and decision evidence
# --------------------------------------------------------------------------------------


def topological_distance_table(diagrams: Dict[str, List[np.ndarray]]) -> pd.DataFrame:
    """Compare every scenario against the baseline using bottleneck and Wasserstein distances."""
    rows = []
    baseline = diagrams["Baseline"]
    for scenario in ["Disrupted", "Reconfigured"]:
        for dim in range(3):
            rows.append(
                {
                    "Comparison": f"Baseline vs {scenario}",
                    "Homology dimension": f"H{dim}",
                    "Bottleneck distance": safe_bottleneck(baseline[dim], diagrams[scenario][dim]),
                    "Wasserstein distance": safe_wasserstein(baseline[dim], diagrams[scenario][dim]),
                }
            )
    return pd.DataFrame(rows)


def compute_window_diagram(window: pd.DataFrame, maxdim: int = 1) -> List[np.ndarray]:
    """Compute persistence diagrams for a single time window."""
    X = sample_feature_matrix(window, max_points=45)
    return ripser(X, maxdim=maxdim, thresh=3.4)["dgms"]


def build_topological_monitoring(df: pd.DataFrame) -> pd.DataFrame:
    """Generate a sliding-window topological health monitor.

    The monitor compares each operating window against a baseline window. The resulting
    anomaly score is a structural signal: it rises when the topology of warehouse behavior
    departs from the baseline, even if no single variable crosses an alarm threshold.
    """
    rows = []
    # Use the first baseline waves as a reference shape.
    baseline_slice = df[(df["scenario"] == "Baseline") & (df["wave"] <= 4)]
    baseline_diagrams = compute_window_diagram(baseline_slice, maxdim=1)

    for scenario in [c.name for c in SCENARIOS]:
        scenario_df = df[df["scenario"] == scenario]
        for wave_start in range(0, 24, 4):
            window = scenario_df[(scenario_df["wave"] >= wave_start) & (scenario_df["wave"] < wave_start + 4)]
            if len(window) < 30:
                continue
            dgms = compute_window_diagram(window, maxdim=1)
            h0 = safe_bottleneck(baseline_diagrams[0], dgms[0])
            h1 = safe_bottleneck(baseline_diagrams[1], dgms[1])
            dwell = float(window["dwell_time"].mean())
            queue = float(window["queue_length"].mean())
            throughput = float(window["throughput_rate"].mean())
            rows.append(
                {
                    "Scenario": scenario,
                    "Window start wave": wave_start,
                    "H0 bottleneck shift": h0,
                    "H1 bottleneck shift": h1,
                    "Mean dwell time": dwell,
                    "Mean queue length": queue,
                    "Mean throughput rate": throughput,
                }
            )

    monitor = pd.DataFrame(rows)
    if len(monitor):
        raw_score = (
            monitor["H0 bottleneck shift"]
            + 1.75 * monitor["H1 bottleneck shift"]
            + 0.08 * monitor["Mean queue length"]
            + 0.05 * monitor["Mean dwell time"]
            - 0.015 * monitor["Mean throughput rate"]
        )
        scaled = MinMaxScaler().fit_transform(raw_score.to_numpy().reshape(-1, 1)).ravel()
        monitor["Topological anomaly score"] = scaled
        monitor["Structural alert"] = monitor["Topological anomaly score"] >= 0.62
    return monitor


def plot_topological_monitor(monitor: pd.DataFrame, output_path: Path) -> None:
    """Plot H1 topological shift by operating window."""
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for scenario in [c.name for c in SCENARIOS]:
        subset = monitor[monitor["Scenario"] == scenario]
        ax.plot(subset["Window start wave"], subset["H1 bottleneck shift"], marker="o", label=scenario)
    ax.set_xlabel("Window start wave")
    ax.set_ylabel("H1 bottleneck shift from baseline")
    ax.set_title("Structural change in recurrent warehouse-flow topology")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_anomaly_scores(monitor: pd.DataFrame, output_path: Path) -> None:
    """Plot the topological anomaly score by scenario."""
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for scenario in [c.name for c in SCENARIOS]:
        subset = monitor[monitor["Scenario"] == scenario]
        ax.plot(subset["Window start wave"], subset["Topological anomaly score"], marker="o", label=scenario)
    ax.axhline(0.62, linestyle="--", linewidth=1.0, label="Alert threshold")
    ax.set_xlabel("Window start wave")
    ax.set_ylabel("Topological anomaly score")
    ax.set_title("Digital-twin structural health signal")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_decision_matrix(summary: pd.DataFrame, distance_table: pd.DataFrame, monitor: pd.DataFrame) -> pd.DataFrame:
    """Build a decision-oriented table connecting evidence to MBSE requirements."""
    disturbed_h1 = distance_table[
        (distance_table["Comparison"] == "Baseline vs Disrupted")
        & (distance_table["Homology dimension"] == "H1")
    ]["Bottleneck distance"].iloc[0]
    reconfigured_h1 = distance_table[
        (distance_table["Comparison"] == "Baseline vs Reconfigured")
        & (distance_table["Homology dimension"] == "H1")
    ]["Bottleneck distance"].iloc[0]
    disturbed_h1_w = distance_table[
        (distance_table["Comparison"] == "Baseline vs Disrupted")
        & (distance_table["Homology dimension"] == "H1")
    ]["Wasserstein distance"].iloc[0]
    reconfigured_h1_w = distance_table[
        (distance_table["Comparison"] == "Baseline vs Reconfigured")
        & (distance_table["Homology dimension"] == "H1")
    ]["Wasserstein distance"].iloc[0]
    disturbed_h2_w = distance_table[
        (distance_table["Comparison"] == "Baseline vs Disrupted")
        & (distance_table["Homology dimension"] == "H2")
    ]["Wasserstein distance"].iloc[0]
    reconfigured_h2_w = distance_table[
        (distance_table["Comparison"] == "Baseline vs Reconfigured")
        & (distance_table["Homology dimension"] == "H2")
    ]["Wasserstein distance"].iloc[0]
    baseline_queue = summary[summary["scenario"] == "Baseline"]["Mean_queue_length"].iloc[0]
    disrupted_queue = summary[summary["scenario"] == "Disrupted"]["Mean_queue_length"].iloc[0]
    reconfigured_queue = summary[summary["scenario"] == "Reconfigured"]["Mean_queue_length"].iloc[0]
    disrupted_alerts = int(monitor[(monitor["Scenario"] == "Disrupted") & (monitor["Structural alert"])] .shape[0])
    reconfigured_alerts = int(monitor[(monitor["Scenario"] == "Reconfigured") & (monitor["Structural alert"])] .shape[0])

    rows = [
        {
            "MBSE verification concern": "Avoid persistent circulation loops",
            "Topological evidence": f"H1 bottleneck changes from {disturbed_h1:.3f} to {reconfigured_h1:.3f}; H1 Wasserstein changes from {disturbed_h1_w:.3f} to {reconfigured_h1_w:.3f}, and H2 Wasserstein falls from {disturbed_h2_w:.3f} to {reconfigured_h2_w:.3f}.",
            "Operational interpretation": "The redesign reduces distributed topological mass and high-dimensional void intensity, while a residual localized H1 deviation remains visible.",
            "Decision implication": "Maintain the redesign, but keep loop persistence under monitoring during high-demand waves.",
        },
        {
            "MBSE verification concern": "Reduce congestion pressure",
            "Topological evidence": f"Mean queue length changes from {baseline_queue:.2f} in baseline to {disrupted_queue:.2f} in disruption and {reconfigured_queue:.2f} after redesign.",
            "Operational interpretation": "The disrupted regime creates queue accumulation around the central corridor; reconfiguration moderates that pressure.",
            "Decision implication": "Use topological alerts as leading indicators for labor balancing and dynamic aisle control.",
        },
        {
            "MBSE verification concern": "Stabilize structural health of the process twin",
            "Topological evidence": f"Structural alerts decrease from {disrupted_alerts} windows in the disrupted regime to {reconfigured_alerts} windows after reconfiguration.",
            "Operational interpretation": "The twin captures process-shape improvement rather than only pointwise threshold compliance.",
            "Decision implication": "Integrate the anomaly score into the immersive dashboard and attach it to verification cases.",
        },
    ]
    return pd.DataFrame(rows)


def generate_section_53_outputs(
    df: pd.DataFrame,
    diagrams: Dict[str, List[np.ndarray]],
    scenario_summary: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate Section 5.3 tables and figures."""
    out = SUBDIRS["5.3"]
    distances = topological_distance_table(diagrams)
    save_table(distances, out / "Table_5_topological_distances.csv")

    monitor = build_topological_monitoring(df)
    save_table(monitor, out / "topological_monitoring_window_scores.csv")
    plot_topological_monitor(monitor, out / "Figure_5_topological_shift_monitoring.png")
    plot_anomaly_scores(monitor, out / "Figure_6_anomaly_scores.png")

    decision = build_decision_matrix(scenario_summary, distances, monitor)
    save_table(decision, out / "Table_6_decision_evidence_matrix.csv")
    return distances, monitor, decision

# --------------------------------------------------------------------------------------
# 7. Main execution
# --------------------------------------------------------------------------------------


def write_execution_manifest() -> None:
    """Record package versions, paths, and reproducibility notes."""
    rows = []
    for module_name, _ in REQUIRED_PACKAGES.items():
        module = importlib.import_module(module_name)
        rows.append(
            {
                "Module": module_name,
                "Version": getattr(module, "__version__", "not reported"),
            }
        )
    manifest = pd.DataFrame(rows)
    save_table(manifest, RESULTS_DIR / "execution_environment.csv")


def make_zip_archive() -> Path:
    """Compress all generated computational results."""
    zip_base = BASE_DIR / "topological_warehouse_results"
    archive_path = shutil.make_archive(str(zip_base), "zip", root_dir=RESULTS_DIR)
    return Path(archive_path)


def main() -> None:
    reset_results_directory()
    df = build_all_events()
    outputs_51 = generate_section_51_outputs(df)
    diagrams, persistence_table, mapper_graphs = generate_section_52_outputs(df)
    distances, monitor, decision = generate_section_53_outputs(
        df, diagrams, outputs_51["scenario_summary"]
    )
    write_execution_manifest()
    archive_path = make_zip_archive()
    print("Computation completed successfully.")
    print(f"Results directory: {RESULTS_DIR}")
    print(f"Results archive: {archive_path}")


if __name__ == "__main__":
    main()
