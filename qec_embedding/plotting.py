"""Plotting helpers: embedding visualizations (Figs. 2-3), routed layouts,
the three-stage panels (Fig. 4), and the ablation curves (Figs. 8-9)."""
from __future__ import annotations

from itertools import cycle
from typing import NamedTuple, Any, Optional, Tuple, Dict, List

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.manifold import MDS, SpectralEmbedding

try:
    import plotly.graph_objects as go
    _HAS_PLOTLY = True
except Exception:
    _HAS_PLOTLY = False

from .pipeline2d import (Coord, Path, split_tripartite, _layout2d, _normalize_pos_dict,
                         assign_to_grid_plain, shortest_path_routes_2d)
from .pipeline3d import _split_tripartite_3d
from .baselines import ABLATION_CASES


def plot_mds_embedding(G):
    """
    Plots a 2D MDS embedding of the tripartite Tanner graph.
    """
    # Compute the shortest path distance matrix
    # distance_matrix = nx.floyd_warshall_numpy(G)
    nodes = list(G.nodes)

    num_nodes = len(nodes)
    distance_matrix = np.full((num_nodes, num_nodes), np.inf)

    for i, source in enumerate(nodes):
        lengths = nx.single_source_dijkstra_path_length(G, source)
        
        for target, dist in lengths.items():
            j = nodes.index(target)
            distance_matrix[i, j] = dist
    
    # Find the best embedding dimension using stress
    stresses = []
    dimensions = range(1,11)
    for dim in dimensions:
        mds = MDS(n_components=dim, metric=True, dissimilarity='precomputed', random_state=42, max_iter=3000, normalized_stress=False)
        mds.fit(distance_matrix)
        stresses.append(mds.stress_)

    # Find the dimension with the minimum stress
    best_dimension = dimensions[np.argmin(stresses)]

    # Use MDS to embed the graph in 2D
    embedding = MDS(n_components=2, metric=True, dissimilarity='precomputed', random_state=42, max_iter=3000, normalized_stress=False)
    coords_2d = embedding.fit_transform(distance_matrix)

    # Separate nodes into their types
    qubit_nodes = [node for node, data in G.nodes(data=True) if data['bipartite'] == 0]
    X_check_nodes = [node for node, data in G.nodes(data=True) if data['bipartite'] == 1]
    Z_check_nodes = [node for node, data in G.nodes(data=True) if data['bipartite'] == 2]

    # Prepare positions for plotting
    pos = {node: coords_2d[i] for i, node in enumerate(G.nodes())}

    # Plot the 2D layout
    plt.figure(figsize=(7, 7))
    nx.draw_networkx_nodes(G, pos, nodelist=qubit_nodes, node_color='mediumorchid', node_size=30, label='Qubit Nodes')
    nx.draw_networkx_nodes(G, pos, nodelist=X_check_nodes, node_color='turquoise', node_size=40, label='X Check Nodes')
    nx.draw_networkx_nodes(G, pos, nodelist=Z_check_nodes, node_color='tomato', node_size=30, label='Z Check Nodes')
    
    # Draw edges
    nx.draw_networkx_edges(G, pos, edge_color='lightgray')
    
    # Draw labels
    # nx.draw_networkx_labels(G, pos, font_size=10, font_color='black')

    # Show legend and plot
    plt.legend(loc='best')
    plt.title('2D MDS Layout of the Tanner Graph')
    plt.show()
    return coords_2d


def plot_spectral_embedding(G):
    """
    Plots a 2D Spectral Embedding of the tripartite Tanner graph.
    """
    # # Convert graph to an adjacency matrix (Spectral Embedding works with adjacency matrix)
    # adjacency_matrix = nx.adjacency_matrix(G).todense()

    # Convert the graph to an adjacency matrix
    adjacency_matrix = nx.adjacency_matrix(G).todense()

    # Compute the degree matrix
    degree_matrix = np.diag(np.sum(adjacency_matrix, axis=1))

    # Compute the Laplacian matrix (standard or normalized)
    laplacian_matrix = degree_matrix - adjacency_matrix  # Standard Laplacian
    # laplacian_matrix = np.eye(len(G)) - np.linalg.inv(np.sqrt(degree_matrix)) @ adjacency_matrix @ np.linalg.inv(np.sqrt(degree_matrix))  # Normalized Laplacian

    # Use Spectral Embedding to embed the graph in 2D
    embedding = SpectralEmbedding(n_components=2, affinity='precomputed', random_state=42)
    # coords_2d = embedding.fit_transform(adjacency_matrix)
    coords_2d = embedding.fit_transform(laplacian_matrix)

    # Separate nodes into their types
    qubit_nodes = [node for node, data in G.nodes(data=True) if data['bipartite'] == 0]
    X_check_nodes = [node for node, data in G.nodes(data=True) if data['bipartite'] == 1]
    Z_check_nodes = [node for node, data in G.nodes(data=True) if data['bipartite'] == 2]

    # Prepare positions for plotting
    pos = {node: coords_2d[i] for i, node in enumerate(G.nodes())}

    # Plot the 2D layout
    plt.figure(figsize=(7, 7))
    nx.draw_networkx_nodes(G, pos, nodelist=qubit_nodes, node_color='mediumorchid', node_size=30, label='Qubit Nodes')
    nx.draw_networkx_nodes(G, pos, nodelist=X_check_nodes, node_color='turquoise', node_size=40, label='X Check Nodes')
    nx.draw_networkx_nodes(G, pos, nodelist=Z_check_nodes, node_color='tomato', node_size=30, label='Z Check Nodes')

    # Draw edges
    nx.draw_networkx_edges(G, pos, edge_color='lightgray',width=1)
    
    # Draw labels
    # nx.draw_networkx_labels(G, pos, font_size=10, font_color='black')

    # Show legend and plot
    plt.legend(loc='best')
    plt.title('2D Spectral Embedding Layout of the Tanner Graph')
    plt.show()
    return coords_2d


def plot_mds_embedding_3d(G, elev=1.5, azim=1.5, scale_factor=5):
    """
    Plots a 3D MDS embedding of the tripartite Tanner graph using Plotly with larger plot size.
    """
    # Compute the shortest path distance matrix
    distance_matrix = nx.floyd_warshall_numpy(G)
    
    # Find the best embedding dimension using stress
    stresses = []
    dimensions = range(1, 11)
    for dim in dimensions:
        mds = MDS(n_components=dim, metric=True, dissimilarity='precomputed', random_state=42, max_iter=3000, normalized_stress=False)
        mds.fit(distance_matrix)
        stresses.append(mds.stress_)

    # Find the dimension with the minimum stress
    best_dimension = dimensions[np.argmin(stresses)]

    # Use MDS to embed the graph in 3D and scale the coordinates
    embedding = MDS(n_components=3, metric=True, dissimilarity='precomputed', random_state=42, max_iter=3000, normalized_stress=False)
    coords_3d = embedding.fit_transform(distance_matrix) * scale_factor  # Apply scale factor to spread out nodes

    # Separate nodes into their types
    qubit_nodes = [node for node, data in G.nodes(data=True) if data['bipartite'] == 0]
    X_check_nodes = [node for node, data in G.nodes(data=True) if data['bipartite'] == 1]
    Z_check_nodes = [node for node, data in G.nodes(data=True) if data['bipartite'] == 2]

    # Prepare positions for plotting
    pos = {node: coords_3d[i] for i, node in enumerate(G.nodes())}

    # Create a 3D scatter plot using Plotly
    fig = go.Figure()

    # Add qubit nodes
    fig.add_trace(go.Scatter3d(
        x=[pos[node][0] for node in qubit_nodes],
        y=[pos[node][1] for node in qubit_nodes],
        z=[pos[node][2] for node in qubit_nodes],
        mode='markers',
        marker=dict(size=3, color='mediumorchid'),  # Increase marker size
        name='Qubit Nodes'
    ))

    # Add X check nodes
    fig.add_trace(go.Scatter3d(
        x=[pos[node][0] for node in X_check_nodes],
        y=[pos[node][1] for node in X_check_nodes],
        z=[pos[node][2] for node in X_check_nodes],
        mode='markers',
        marker=dict(size=4, color='turquoise'),  # Increase marker size
        name='X Check Nodes'
    ))

    # Add Z check nodes
    fig.add_trace(go.Scatter3d(
        x=[pos[node][0] for node in Z_check_nodes],
        y=[pos[node][1] for node in Z_check_nodes],
        z=[pos[node][2] for node in Z_check_nodes],
        mode='markers',
        marker=dict(size=3, color='tomato'),  # Increase marker size
        name='Z Check Nodes'
    ))

    # Add edges as lines
    for edge in G.edges():
        fig.add_trace(go.Scatter3d(
            x=[pos[edge[0]][0], pos[edge[1]][0], None],
            y=[pos[edge[0]][1], pos[edge[1]][1], None],
            z=[pos[edge[0]][2], pos[edge[1]][2], None],
            mode='lines',
            line=dict(color='darkgray', width=2),
            hoverinfo='none'
        ))

    # Update layout with larger size and axis scaling
    fig.update_layout(
        scene=dict(
            xaxis=dict(title='X axis'),
            yaxis=dict(title='Y axis'),
            zaxis=dict(title='Z axis'),
            aspectmode='cube',  # Keep axes proportional
            camera=dict(eye=dict(x=elev, y=azim, z=2)),
        ),
        title='3D MDS Layout of the Tanner Graph (Scaled)',
        showlegend=True,
        width=1000,  # Increased width
        height=800,  # Increased height
    )

    # Show the plot
    fig.show()
    return coords_3d


def plot_spectral_embedding_3d_scaled(G, elev=1.5, azim=1.5):
    """
    Plots a 3D Spectral Embedding of the tripartite Tanner graph using Plotly with scaled coordinates
    such that the shortest edge length is 1.
    """
    # Compute the adjacency matrix of the graph
    adjacency_matrix = nx.adjacency_matrix(G).todense()

    # Use Spectral Embedding to embed the graph in 3D
    embedding = SpectralEmbedding(n_components=3, affinity='precomputed', random_state=42)
    coords_3d = embedding.fit_transform(adjacency_matrix)

    # Prepare positions for scaling
    pos = {node: coords_3d[i] for i, node in enumerate(G.nodes())}

    # Scale the embedding to ensure the shortest edge has length 1
    min_edge_length = float('inf')

    # Compute the lengths of all edges
    for u, v in G.edges():
        edge_length = np.linalg.norm(np.array(pos[u]) - np.array(pos[v]))
        if edge_length < min_edge_length:
            min_edge_length = edge_length

    # Scale all coordinates so the shortest edge has length 1
    if min_edge_length > 0:  # Avoid division by zero
        scale_factor = 1 / min_edge_length
        for node in pos:
            pos[node] = np.array(pos[node]) * scale_factor

    # Separate nodes into their types
    qubit_nodes = [node for node, data in G.nodes(data=True) if data['bipartite'] == 0]
    X_check_nodes = [node for node, data in G.nodes(data=True) if data['bipartite'] == 1]
    Z_check_nodes = [node for node, data in G.nodes(data=True) if data['bipartite'] == 2]

    # Create a 3D scatter plot using Plotly
    fig = go.Figure()

    # Add qubit nodes
    fig.add_trace(go.Scatter3d(
        x=[pos[node][0] for node in qubit_nodes],
        y=[pos[node][1] for node in qubit_nodes],
        z=[pos[node][2] for node in qubit_nodes],
        mode='markers',
        marker=dict(size=3, color='mediumorchid'),
        name='Qubit Nodes'
    ))

    # Add X check nodes
    fig.add_trace(go.Scatter3d(
        x=[pos[node][0] for node in X_check_nodes],
        y=[pos[node][1] for node in X_check_nodes],
        z=[pos[node][2] for node in X_check_nodes],
        mode='markers',
        marker=dict(size=4, color='turquoise'),
        name='X Check Nodes'
    ))

    # Add Z check nodes
    fig.add_trace(go.Scatter3d(
        x=[pos[node][0] for node in Z_check_nodes],
        y=[pos[node][1] for node in Z_check_nodes],
        z=[pos[node][2] for node in Z_check_nodes],
        mode='markers',
        marker=dict(size=3, color='tomato'),
        name='Z Check Nodes'
    ))

    # Add edges as lines
    for edge in G.edges():
        fig.add_trace(go.Scatter3d(
            x=[pos[edge[0]][0], pos[edge[1]][0], None],
            y=[pos[edge[0]][1], pos[edge[1]][1], None],
            z=[pos[edge[0]][2], pos[edge[1]][2], None],
            mode='lines',
            line=dict(color='darkgray', width=1),
            hoverinfo='none'
        ))

    # Update layout with larger size and axis scaling
    fig.update_layout(
        scene=dict(
            xaxis=dict(title='X axis'),
            yaxis=dict(title='Y axis'),
            zaxis=dict(title='Z axis'),
            aspectmode='cube',  # Keep axes proportional
            camera=dict(eye=dict(x=elev, y=azim, z=2)),
        ),
        title='3D Spectral Embedding Layout of the Tanner Graph (Scaled)',
        showlegend=True,
        width=800,  # Increased width
        height=800,  # Increased height
    )

    # Show the plot
    fig.show()
    return pos


STYLE2D = {
    'Q': {'color':'mediumorchid', 'marker':'o', 'size':80, 'label':'Qubit'},
    'X': {'color':'turquoise',    'marker':'s', 'size':80, 'label':'X check'},
    'Z': {'color':'tomato',       'marker':'^', 'size':80, 'label':'Z check'},
    'E': {'color':'lightgray',    'width':1.0},
    'R': {'width':2.0},
}


def plot_grid_routes_tripartite_2d(G:nx.Graph, pins:Dict[int,Coord], routes:Dict[Tuple[int,int],Path],
                                   *, show_raw_edges:bool=False, show_labels:bool=False, title:str|None=None):
    import matplotlib.pyplot as plt
    from itertools import cycle
    Q,X,Z = split_tripartite(G)
    plt.figure(figsize=(7,7))
    if show_raw_edges:
        for u,v in G.edges():
            if u in pins and v in pins:
                plt.plot([pins[u][0],pins[v][0]],[pins[u][1],pins[v][1]],
                         color=STYLE2D['E']['color'], linewidth=STYLE2D['E']['width'], zorder=1)
    palette = cycle(["#1f77b4","#2ca02c","#9467bd","#17becf","#e377c2","#7f7f7f","#a6cee3","#b2df8a","#cab2d6","#9edae5"])
    for path in routes.values():
        if not path or len(path)<2: continue
        xs,ys = zip(*path)
        plt.plot(xs,ys, linewidth=STYLE2D['R']['width'], color=next(palette), alpha=0.9, zorder=2)
    def _scatter(nodes,key):
        if not nodes: return
        xs=[pins[n][0] for n in nodes if n in pins]; ys=[pins[n][1] for n in nodes if n in pins]
        plt.scatter(xs,ys, c=STYLE2D[key]['color'], s=STYLE2D[key]['size'], marker=STYLE2D[key]['marker'],
                    edgecolors='white', linewidths=0.5, label=STYLE2D[key]['label'], zorder=3)
    _scatter(Q,'Q'); _scatter(X,'X'); _scatter(Z,'Z')
    if show_labels:
        for n,(x,y) in pins.items(): plt.text(x,y,str(n),fontsize=7,ha='center',va='center')
    plt.axis('equal'); plt.grid(True, alpha=0.2)
    if title: plt.title(title)
    if any([Q,X,Z]): plt.legend(loc='best')
    plt.tight_layout(); plt.show()


STYLE3D = {
    'Q': dict(color='mediumorchid', mpl_marker='o', px_symbol='circle',  size=3,  label='Qubit'),
    'X': dict(color='turquoise',    mpl_marker='s', px_symbol='square',  size=3,  label='X check'),
    'Z': dict(color='tomato',       mpl_marker='^', px_symbol='diamond', size=3,  label='Z check'),
    'E': dict(color='#BBBBBB', width=1.0, alpha=0.35),
}


def plot_routes_3d(
    pins: Dict[int, Coord3D],
    routes: Dict[Tuple[int, int], Path3D],
    *,
    geometry: str = "oct",
    G: Optional[nx.Graph] = None,
    show_unrouted_edges: bool = False,
    show_labels: bool = False,
    node_size: int = 3,
    route_width: int = 4,
    title: Optional[str] = None,
    classic_colors: bool = True,
    show_raw_edges: bool = False,
    force_tripartite: Optional[bool] = None
):
    if not pins:
        print("plot_routes_3d: no pins."); return

    geom = "Octilinear (26-neigh)" if geometry.lower().startswith("oct") else "Rectilinear (6-neigh)"
    title = title or f"3D {geom} Routes"

    tripartite = False
    if force_tripartite is True:
        tripartite = (G is not None)
    elif force_tripartite is False:
        tripartite = False
    else:
        if G is not None:
            Q, X, Z = _split_tripartite_3d(G)
            tripartite = any([Q, X, Z]) and (len(Q)+len(X)+len(Z) == G.number_of_nodes())

    unrouted_edges = []
    if show_unrouted_edges and G is not None:
        def _norm(a,b): return (a,b) if a <= b else (b,a)
        routed = {_norm(u,v) for (u,v) in routes.keys()}
        for (u,v) in G.edges():
            e = _norm(u,v)
            if e not in routed and u in pins and v in pins:
                unrouted_edges.append(e)

    if _HAS_PLOTLY and 'go' in globals():
        import itertools
        fig = go.Figure()

        palette = itertools.cycle([
            "#1f77b4","#2ca02c","#9467bd","#17becf",
            "#e377c2","#7f7f7f","#a6cee3","#b2df8a",
            "#cab2d6","#9edae5"
        ]) if classic_colors else itertools.cycle(["#1f77b4"])

        for (u,v), path in routes.items():
            if not path or len(path) < 2: continue
            x, y, z = zip(*path)
            fig.add_trace(go.Scatter3d(
                x=x, y=y, z=z,
                mode="lines",
                line=dict(width=route_width, color=next(palette)),
                opacity=0.85,
                name=f"{u}–{v}",
                showlegend=False
            ))

        if show_raw_edges and G is not None:
            for (u,v) in G.edges():
                if u not in pins or v not in pins: continue
                fig.add_trace(go.Scatter3d(
                    x=[pins[u][0], pins[v][0]],
                    y=[pins[u][1], pins[v][1]],
                    z=[pins[u][2], pins[v][2]],
                    mode="lines",
                    line=dict(width=STYLE3D['E']['width'], color=STYLE3D['E']['color']),
                    opacity=STYLE3D['E']['alpha'],
                    name="Tanner edge",
                    showlegend=False
                ))

        if tripartite and G is not None:
            Q, X, Z = _split_tripartite_3d(G)
            for nodes, key in [(Q,'Q'), (X,'X'), (Z,'Z')]:
                if not nodes: continue
                xs = [pins[n][0] for n in nodes if n in pins]
                ys = [pins[n][1] for n in nodes if n in pins]
                zs = [pins[n][2] for n in nodes if n in pins]
                fig.add_trace(go.Scatter3d(
                    x=xs, y=ys, z=zs,
                    mode="markers" if not show_labels else "markers+text",
                    text=[str(n) for n in nodes] if show_labels else None,
                    textposition="top center",
                    marker=dict(
                        size=STYLE3D[key]['size'],
                        color=STYLE3D[key]['color'],
                        symbol=STYLE3D[key]['px_symbol']
                    ),
                    name=STYLE3D[key]['label'],
                    showlegend=True
                ))
        else:
            nodes_sorted = sorted(pins.keys())
            xs = [pins[n][0] for n in nodes_sorted]
            ys = [pins[n][1] for n in nodes_sorted]
            zs = [pins[n][2] for n in nodes_sorted]
            fig.add_trace(go.Scatter3d(
                x=xs, y=ys, z=zs,
                mode="markers" if not show_labels else "markers+text",
                text=[str(n) for n in nodes_sorted] if show_labels else None,
                textposition="top center",
                marker=dict(size=node_size, color="black"),
                name="pins",
                showlegend=False
            ))

        fig.update_layout(
            scene_aspectmode="data",
            title=title,
            margin=dict(l=0, r=0, b=0, t=42),
            showlegend=True if tripartite else False
        )
        fig.show()
        return

    elif 'plt' in globals() and plt is not None:
        import itertools
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        colors = itertools.cycle(plt.rcParams["axes.prop_cycle"].by_key()["color"]) \
                 if classic_colors else itertools.cycle(["#1f77b4"])
        for path in routes.values():
            if not path or len(path) < 2: continue
            x, y, z = zip(*path)
            ax.plot(x, y, z, linewidth=route_width, color=next(colors), alpha=0.9)

        if show_raw_edges and G is not None:
            for (u,v) in G.edges():
                if u not in pins or v not in pins: continue
                ax.plot(
                    [pins[u][0], pins[v][0]],
                    [pins[u][1], pins[v][1]],
                    [pins[u][2], pins[v][2]],
                    linewidth=STYLE3D['E']['width'],
                    color=STYLE3D['E']['color'],
                    alpha=STYLE3D['E']['alpha'],
                    linestyle='--'
                )

        if tripartite and G is not None:
            Q, X, Z = _split_tripartite_3d(G)
            def _scatter(nodes, key):
                if not nodes: return
                xs = [pins[n][0] for n in nodes if n in pins]
                ys = [pins[n][1] for n in nodes if n in pins]
                zs = [pins[n][2] for n in nodes if n in pins]
                ax.scatter(xs, ys, zs,
                           s=max(1, STYLE3D[key]['size'])**2,
                           c=STYLE3D[key]['color'],
                           marker=STYLE3D[key]['mpl_marker'],
                           edgecolors='white', linewidths=0.5, label=STYLE3D[key]['label'])
            _scatter(Q,'Q'); _scatter(X,'X'); _scatter(Z,'Z')
        else:
            xs, ys, zs = zip(*[pins[n] for n in sorted(pins)])
            ax.scatter(xs, ys, zs, s=node_size**2, c='black', edgecolors='white', linewidths=0.5)

        try:
            xs, ys, zs = zip(*pins.values())
            xr = max(xs) - min(xs); yr = max(ys) - min(ys); zr = max(zs) - min(zs)
            ax.set_box_aspect((max(xr,1), max(yr,1), max(zr,1)))
        except Exception:
            pass

        ax.set_title(title); ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
        if tripartite: ax.legend(loc='best')
        plt.tight_layout(); plt.show()
        return
    else:
        print("Plotting skipped (install plotly or matplotlib).")


class StageArtifacts(NamedTuple):
    raw: Dict[int, Tuple[float, float]]                  # Stage-1 continuous (unit box)
    pins: Dict[int, Coord]                               # Stage-2 snapped integer grid
    routes: Dict[Tuple[int,int], Path]                   # Stage-3 routed paths
    nets: List[Tuple[int,int]]                           # Nets used for routing (sorted)
    cfg: Dict[str, Any]


def embed_2d_with_artifacts(
    G: nx.Graph,
    *,
    geometry: str = "oct",
    scale: float = 8.0,
    layout: str = "spectral",
    use_mst: bool = False,
    pos_attr: Optional[str] = None,
    seed: int = 42,
) -> StageArtifacts:
    """Run the same pipeline as embed_2d(), but keep Stage-1/2/3 artifacts."""
    if not nx.is_connected(G):
        raise ValueError("Input graph must be connected.")
    nets = sorted((min(u,v), max(u,v))
                  for (u,v) in (nx.minimum_spanning_tree(G).edges() if use_mst else G.edges()))
    # Stage 1
    if pos_attr and all(pos_attr in G.nodes[n] for n in G.nodes):
        raw = {n: tuple(map(float, G.nodes[n][pos_attr])) for n in G.nodes}  # type: ignore
        raw = _normalize_pos_dict({n: (raw[n][0], raw[n][1]) for n in G.nodes()}, target_scale=1.0)
    else:
        raw = _layout2d(G, layout=layout, seed=seed)
    # Stage 2
    pins = assign_to_grid_plain(G, raw, geometry=geometry, scale=scale)
    # Stage 3
    routes = shortest_path_routes_2d(pins, nets, geometry=geometry)
    cfg = dict(geometry=geometry, scale=scale, layout=layout, use_mst=use_mst, seed=seed)
    return StageArtifacts(raw=raw, pins=pins, routes=routes, nets=nets, cfg=cfg)


def plot_stage1_continuous(
    G: nx.Graph,
    raw: Dict[int, Tuple[float,float]],
    *,
    show_edges: bool = True,
    title: Optional[str] = None,
    scale: Optional[float] = None,
):
    """Plot continuous embedding; if scale is given, plot on scaled coordinates."""
    ax = plt.gca(); ax.set_aspect('equal', adjustable='box')

    if scale is not None:
        raw = {n: (scale*x, scale*y) for n, (x, y) in raw.items()}

    if show_edges:
        for u, v in G.edges():
            if u in raw and v in raw:
                ax.plot([raw[u][0], raw[v][0]], [raw[u][1], raw[v][1]],
                        color=STYLE2D['E']['color'], linewidth=STYLE2D['E']['width'],
                        zorder=1, alpha=0.8)

    # tripartite scatter
    Q, X, Z = split_tripartite(G)
    def _scatter(nodes, key):
        if not nodes: return
        xs = [raw[n][0] for n in nodes if n in raw]
        ys = [raw[n][1] for n in nodes if n in raw]
        ax.scatter(xs, ys, c=STYLE2D[key]['color'], s=STYLE2D[key]['size'],
                   marker=STYLE2D[key]['marker'], edgecolors='white', linewidths=0.5,
                   label=STYLE2D[key]['label'], zorder=2)
    _scatter(Q, 'Q'); _scatter(X, 'X'); _scatter(Z, 'Z')

    if title: ax.set_title(title)
    ax.grid(True, alpha=0.2); plt.tight_layout()


def plot_stage2_assignment(G: nx.Graph, pins: Dict[int, Coord],
                           *, title: Optional[str] = None, show_raw_edges: bool = True):
    ax = plt.gca(); ax.set_aspect('equal', adjustable='box')
    Q,X,Z = split_tripartite(G)
    def _scatter(nodes, key):
        pts = [pins[n] for n in nodes if n in pins]
        if not pts: return
        xs, ys = zip(*pts)
        ax.scatter(xs, ys, c=STYLE2D[key]['color'], s=STYLE2D[key]['size'], marker=STYLE2D[key]['marker'],
                   edgecolors='white', linewidths=0.5, label=STYLE2D[key]['label'], zorder=3)
    _scatter(Q,'Q'); _scatter(X,'X'); _scatter(Z,'Z')
    if show_raw_edges:
        for u,v in G.edges():
            if u in pins and v in pins:
                ax.plot([pins[u][0],pins[v][0]],[pins[u][1],pins[v][1]],
                        color=STYLE2D['E']['color'], linewidth=STYLE2D['E']['width'], alpha=0.35, zorder=1)
    if title: ax.set_title(title)
    ax.grid(True, alpha=0.2); plt.tight_layout()


def plot_stage3_routing_ax(ax, G: nx.Graph, pins: Dict[int, Coord],
                           routes: Dict[Tuple[int,int], Path],
                           *, show_raw_edges: bool = False, title: Optional[str] = None):
    ax.set_aspect('equal', adjustable='box')
    if show_raw_edges:
        for u, v in G.edges():
            if u in pins and v in pins:
                ax.plot([pins[u][0], pins[v][0]], [pins[u][1], pins[v][1]],
                        color=STYLE2D['E']['color'], linewidth=STYLE2D['E']['width'],
                        alpha=0.35, zorder=1)
    palette = cycle(["#1f77b4","#2ca02c","#9467bd","#17becf",
                     "#e377c2","#7f7f7f","#a6cee3","#b2df8a",
                     "#cab2d6","#9edae5"])
    for path in routes.values():
        if len(path) >= 2:
            xs, ys = zip(*path)
            ax.plot(xs, ys, linewidth=STYLE2D['R']['width'], color=next(palette), alpha=0.95, zorder=2)
    Q, X, Z = split_tripartite(G)
    def _scatter(nodes, key):
        pts = [pins[n] for n in nodes if n in pins]
        if not pts: return
        xs, ys = zip(*pts)
        ax.scatter(xs, ys, c=STYLE2D[key]['color'], s=STYLE2D[key]['size'], marker=STYLE2D[key]['marker'],
                   edgecolors='white', linewidths=0.5, label=STYLE2D[key]['label'], zorder=3)
    _scatter(Q,'Q'); _scatter(X,'X'); _scatter(Z,'Z')
    if title: ax.set_title(title)
    if any([Q,X,Z]): ax.legend(loc='best')
    ax.grid(True, alpha=0.2)


def _common_limits(raw: Dict[int, Tuple[float,float]],
                   pins: Dict[int, Coord],
                   routes: Dict[Tuple[int,int], Path],
                   *, s0: float, mode: str = "pins", pad: float = 0.6):
    """Compute a shared axis range for three panels."""
    def bbox_of_pts(pts):
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        return (min(xs), max(xs), min(ys), max(ys))
    p_pts = list(pins.values()) or [(0,0)]
    px0, px1, py0, py1 = bbox_of_pts(p_pts)
    if mode == "pins":
        minx, maxx, miny, maxy = px0, px1, py0, py1
    else:
        all_pts = p_pts[:]
        for path in routes.values(): all_pts.extend(path)
        all_pts.extend([(s0*x, s0*y) for (x,y) in raw.values()])
        minx, maxx, miny, maxy = bbox_of_pts(all_pts)
    dx, dy = maxx - minx, maxy - miny
    pad_x, pad_y = max(pad, 0.05*dx), max(pad, 0.05*dy)
    return (minx - pad_x, maxx + pad_x, miny - pad_y, maxy + pad_y)


def render_three_stage_panels(
    G: nx.Graph,
    *,
    geometry: str = "oct",
    layout: str = "spectral",
    s0: float = 8.0,
    seed: int = 42,
    show_edges_stage1: bool = True,
    show_edges_stage2: bool = True,
    figsize: Tuple[float, float] = (13, 4.5),
    suptitle: Optional[str] = None,
    savepath: Optional[str] = None,
    align_mode: str = "pins",
) -> StageArtifacts:
    """Create a 3-panel figure (Stage-1/2/3) with aligned axes; return artifacts."""
    art = embed_2d_with_artifacts(
        G, geometry=geometry, scale=s0, layout=layout,
        seed=seed
    )
    fig, axes = plt.subplots(1, 3, figsize=figsize, sharex=True, sharey=True)
    for ax in axes: ax.set_aspect('equal', adjustable='box')
    x0, x1, y0, y1 = _common_limits(art.raw, art.pins, art.routes, s0=s0, mode=align_mode, pad=0.6)
    for ax in axes: ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)

    plt.sca(axes[0])
    plot_stage1_continuous(
        G, art.raw,
        show_edges=show_edges_stage1,
        title=f"Stage 1: continuous (scaled by s={s0:g})",
        scale=s0,
    )

#

    plt.sca(axes[1])
    plot_stage2_assignment(G, art.pins, title=f"Stage 2: assignment (s={s0:g}, {geometry})", show_raw_edges=True)
    plot_stage3_routing_ax(axes[2], G, art.pins, art.routes, show_raw_edges=False, title="Stage 3: shortest-path routing")

    if suptitle: fig.suptitle(suptitle, y=1.02)
    plt.tight_layout()
    if savepath: fig.savefig(savepath, bbox_inches="tight", dpi=300)
    plt.show()
    return art


ABLATION_STYLE = {
    "main": {"color": "#111111", "marker": "o", "linestyle": "-", "linewidth": 2.4},
    "wo_continuous_embedding": {"color": "#0072B2", "marker": "s", "linestyle": "-", "linewidth": 1.9},
    "wo_grid_assignment": {"color": "#D55E00", "marker": "^", "linestyle": "-", "linewidth": 1.9},
    "wo_shortest_path_routing": {"color": "#CC79A7", "marker": "D", "linestyle": "-", "linewidth": 1.9},
    "wo_all": {"color": "#666666", "marker": "x", "linestyle": "--", "linewidth": 1.9},
}


def plot_ablation_results(
    results: dict[str, dict],
    *,
    title_prefix: str = "Ablation",
    savepath: str | None = None,
):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()
    metrics = [("J", "J(s)"), ("F", "Footprint F(s)"), ("UB", "UB(s)"), ("ParLB", "ParLB(s)")]

    for ax, (metric, ylabel) in zip(axes, metrics):
        for case in ABLATION_CASES:
            res = results[case["key"]]
            style = ABLATION_STYLE.get(case["key"], {})
            ax.plot(
                res["s"],
                res[metric],
                label=res["label"],
                markersize=4.5,
                markerfacecolor="white",
                markeredgewidth=1.2,
                **style,
            )
        ax.set_xlabel("scale s")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title_prefix}: {ylabel}")
        ax.grid(True, alpha=0.25)

    axes[0].legend(loc="best", frameon=True)
    plt.tight_layout()
    if savepath:
        fig.savefig(savepath, bbox_inches="tight")
        print(f"[saved] figure -> {savepath}")
    plt.show()


def print_ablation_best_summary(results: dict[str, dict]):
    print("\n[best summary]")
    for case in ABLATION_CASES:
        best = results[case["key"]]["best"]
        print(
            f"{best['label']:<28} | s={best['scale']:>5.2f} | "
            f"F={best['F']:>6.1f} | UB={best['UB']:>6.1f} | "
            f"ParLB={best['ParLB']:>6.1f} | W={best['W']:>6.1f} | J={best['J']:>8.2f}"
        )


LAYOUT_VARIANT_CASES = [
    {
        "key": "layout_spectral",
        "label": "spectral",
        "embedding": "spectral",
        "assignment": "hungarian",
        "routing": "shortest",
    },
    {
        "key": "layout_spring",
        "label": "spring",
        "embedding": "spring",
        "assignment": "hungarian",
        "routing": "shortest",
    },
    {
        "key": "layout_mds",
        "label": "MDS",
        "embedding": "mds",
        "assignment": "hungarian",
        "routing": "shortest",
    },
]


LAYOUT_STYLE = {
    "layout_spectral": {"color": "#111111", "marker": "o", "linestyle": "-", "linewidth": 2.4},
    "layout_spring": {"color": "#009E73", "marker": "s", "linestyle": "-", "linewidth": 2.0},
    "layout_mds": {"color": "#E69F00", "marker": "^", "linestyle": "-", "linewidth": 2.0},
}


def plot_layout_variant_results(
    results: dict[str, dict],
    *,
    title_prefix: str = "Continuous embedding variant",
    savepath: str | None = None,
):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()
    metrics = [("J", "J(s)"), ("F", "Footprint F(s)"), ("UB", "UB(s)"), ("ParLB", "ParLB(s)")]

    for ax, (metric, ylabel) in zip(axes, metrics):
        for case in LAYOUT_VARIANT_CASES:
            res = results[case["key"]]
            style = LAYOUT_STYLE.get(case["key"], {})
            ax.plot(
                res["s"],
                res[metric],
                label=res["label"],
                markersize=4.5,
                markerfacecolor="white",
                markeredgewidth=1.2,
                **style,
            )
        ax.set_xlabel("scale s")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title_prefix}: {ylabel}")
        ax.grid(True, alpha=0.25)

    axes[0].legend(loc="best", frameon=True)
    plt.tight_layout()
    if savepath:
        fig.savefig(savepath, bbox_inches="tight")
        print(f"[saved] figure -> {savepath}")
    plt.show()


def print_layout_variant_best_summary(results: dict[str, dict]):
    print("\n[continuous embedding variant best summary]")
    ranked = []
    for case in LAYOUT_VARIANT_CASES:
        best = results[case["key"]]["best"]
        ranked.append(best)
        print(
            f"{best['label']:<10} | s={best['scale']:>5.2f} | "
            f"F={best['F']:>6.1f} | UB={best['UB']:>6.1f} | "
            f"ParLB={best['ParLB']:>6.1f} | W={best['W']:>6.1f} | J={best['J']:>8.2f}"
        )

    winner = min(ranked, key=lambda r: r["J"])
    print(f"\n[winner by J] {winner['label']} at s={winner['scale']:.2f}, J={winner['J']:.2f}")
