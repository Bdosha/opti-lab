"""Рисунок сети: слева базы, справа точки, на дуге поток и лимит."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


def save_network(data, flow, path):
    path = Path(path)
    graph = nx.DiGraph()
    for name, crews in zip(data["bases"], data["supply"]):
        graph.add_node(f"б:{name}", kind="base", label=f"{name}\n{crews:.0f} бр.")
    for name, need in zip(data["points"], data["demand"]):
        graph.add_node(f"т:{name}", kind="point", label=f"{name}\nнужно {need:.0f}")

    for i, base in enumerate(data["bases"]):
        for j, point in enumerate(data["points"]):
            if flow[i, j] <= 1e-6:
                continue
            graph.add_edge(
                f"б:{base}",
                f"т:{point}",
                flow=float(flow[i, j]),
                cap=float(data["cap"][i, j]),
                hours=float(data["hours"][i, j]),
            )

    pos = {}
    for k, name in enumerate(data["bases"]):
        pos[f"б:{name}"] = (0.0, -k * 2.3)
    span = (len(data["bases"]) - 1) * 2.3
    for k, name in enumerate(data["points"]):
        y = 0.0 if len(data["points"]) == 1 else -k * span / (len(data["points"]) - 1)
        pos[f"т:{name}"] = (3.4, y)

    fig, ax = plt.subplots(figsize=(12, 9))
    nx.draw_networkx_nodes(
        graph,
        pos,
        nodelist=[f"б:{n}" for n in data["bases"]],
        node_color="#3d6b4f",
        node_size=1400,
        ax=ax,
    )
    nx.draw_networkx_nodes(
        graph,
        pos,
        nodelist=[f"т:{n}" for n in data["points"]],
        node_color="#3d5a80",
        node_size=1400,
        ax=ax,
    )
    labels = {n: graph.nodes[n]["label"] for n in graph.nodes}
    nx.draw_networkx_labels(graph, pos, labels=labels, font_size=8, font_color="white", ax=ax)

    edges = list(graph.edges())
    widths = [1 + 2.2 * graph.edges[e]["flow"] for e in edges]
    colors = []
    for e in edges:
        rec = graph.edges[e]
        colors.append("#9b2226" if rec["flow"] >= rec["cap"] - 1e-6 else "#6c757d")
    nx.draw_networkx_edges(
        graph,
        pos,
        edgelist=edges,
        width=widths,
        edge_color=colors,
        arrows=True,
        arrowsize=12,
        connectionstyle="arc3,rad=0.04",
        ax=ax,
    )
    # Подпись стоит у базы, стопкой по её исходящим дорогам, а не в общей середине графа.
    by_base = {}
    for e in edges:
        by_base.setdefault(e[0], []).append(e)
    for src, group in by_base.items():
        group.sort(key=lambda e: pos[e[1]][1], reverse=True)
        x0, y0 = pos[src]
        for k, e in enumerate(group):
            rec = graph.edges[e]
            point = e[1].split(":", 1)[1]
            ax.text(
                x0 + 0.42,
                y0 - 0.34 * k,
                f"{point}: {rec['flow']:.0f}/{rec['cap']:.0f}, {rec['hours']:.2f} ч",
                fontsize=8,
                ha="left",
                va="center",
                color="#9b2226" if rec["flow"] >= rec["cap"] - 1e-6 else "#333333",
                bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.9},
            )
    ax.set_title("Красным — дорога забита до лимита. Подпись: поток/лимит и часы в пути")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
