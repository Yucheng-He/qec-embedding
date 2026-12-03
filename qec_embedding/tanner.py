"""Stabilizer parsing and tripartite Tanner graphs.

Data nodes have attribute bipartite=0, X-check nodes bipartite=1 and Z-check
nodes bipartite=2. For non-CSS generators the X and Z parts of each generator
are placed on separate check nodes (symplectic representation).
"""
import numpy as np
import networkx as nx


def pauli_to_symplectic(pauli_str):
    n = len(pauli_str)
    hx = np.zeros(n, dtype=int)
    hz = np.zeros(n, dtype=int)

    for i, p in enumerate(pauli_str):
        if p == 'I':
            hx[i] = 0
            hz[i] = 0
        elif p == 'X':
            hx[i] = 1
            hz[i] = 0
        elif p == 'Y':
            hx[i] = 1
            hz[i] = 1
        elif p == 'Z':
            hx[i] = 0
            hz[i] = 1

    return hx, hz


def generate_hx_hz(stabilizers):
    num_stabilizers = len(stabilizers)
    num_qubits = len(stabilizers[0])
    hx_matrix = np.zeros((num_stabilizers, num_qubits), dtype=int)
    hz_matrix = np.zeros((num_stabilizers, num_qubits), dtype=int)

    for i, stabilizer in enumerate(stabilizers):
        hx, hz = pauli_to_symplectic(stabilizer)
        hx_matrix[i, :] = hx
        hz_matrix[i, :] = hz

    zero_rows_x = np.all(hx_matrix == 0, axis=1)
    zero_rows_z = np.all(hz_matrix == 0, axis=1)

    hx_matrix = hx_matrix[~zero_rows_x, :]
    hz_matrix = hz_matrix[~zero_rows_z, :]

    return hx_matrix, hz_matrix


def generate_tripartite_tanner_graph(X, Z):
    """
    Parameters:
    X (list of lists): The X part of the quantum parity check matrix.
    Z (list of lists): The Z part of the quantum parity check matrix.
    Returns:
    G (networkx.Graph): The tripartite Tanner graph as a graph object.
    """
    # Create an empty graph
    G = nx.Graph()
    num_qubits = len(X[0]) if len(X) > 0 else len(Z[0])  # Number of qubits (columns of the matrices)
    num_X_checks = len(X)  # Number of X checks (rows in X matrix)
    num_Z_checks = len(Z)  # Number of Z checks (rows in Z matrix)

    # Add variable nodes (qubits)
    for j in range(num_qubits):
        G.add_node(f'q{j+1}', bipartite=0)  # Add qubit nodes to the first partition

    # Add X check nodes (bit-flip checks)
    for i in range(num_X_checks):
        G.add_node(f'Xc{i+1}', bipartite=1)  # Add X check nodes to the second partition

    # Add Z check nodes (phase-flip checks)
    for i in range(num_Z_checks):
        G.add_node(f'Zc{i+1}', bipartite=2)  # Add Z check nodes to the third partition

    # Add edges for X checks
    for i in range(num_X_checks):
        for j in range(num_qubits):
            if X[i][j] != 0:  # If the entry is non-zero, connect the X check node to the qubit node
                G.add_edge(f'Xc{i+1}', f'q{j+1}')

    # Add edges for Z checks
    for i in range(num_Z_checks):
        for j in range(num_qubits):
            if Z[i][j] != 0:  # If the entry is non-zero, connect the Z check node to the qubit node
                G.add_edge(f'Zc{i+1}', f'q{j+1}')

    return G
