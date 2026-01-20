import argparse
import ast

import pandas as pd
import networkx as nx
from community import community_louvain
from sklearn.neighbors import NearestNeighbors
import umap.umap_ as umap
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_graph(X, threshold, n_neighbors=10):
    """
    Build similarity graph from embeddings
    1) Find k-nearest neighbors
    2) Add edges where similarity > threshold
    """
    n_samples = X.shape[0]
    nbrs = NearestNeighbors(n_neighbors=n_neighbors+1, metric='euclidean').fit(X)
    distances, indices = nbrs.kneighbors(X)

    G = nx.Graph()
    G.add_nodes_from(range(n_samples))

    for i in range(n_samples):
        for j in indices[i, 1:]:
            sim = np.dot(X[i], X[j])  # cosine similarity
            if sim >= threshold:
                G.add_edge(i, j, weight=sim)
    
    return G


def run_louvain(G):
    """Run Louvain community detection"""
    partition = community_louvain.best_partition(G, weight='weight')
    return np.array([partition[i] for i in range(G.number_of_nodes())])


def parent_clustering(X, threshold=0.73, n_neighbors=10):
    """First level: Parent clusters"""
    G_parent = build_graph(X, threshold=threshold, n_neighbors=n_neighbors)
    parent_labels = run_louvain(G_parent)
    return parent_labels


def subcluster_if_large(X, parent_labels, max_size=50, sub_threshold=0.83, n_neighbors=10):
    """Second level: Subcluster large parents"""
    article_labels = np.array(parent_labels, copy=True)
    current_max_label = article_labels.max()

    for p_lbl in np.unique(parent_labels):
        idxs = np.where(parent_labels == p_lbl)[0]
        if len(idxs) > max_size:
            # Subcluster with stricter threshold
            X_sub = X[idxs]
            G_sub = build_graph(X_sub, threshold=sub_threshold, n_neighbors=n_neighbors)
            sub_labs = run_louvain(G_sub)
            
            # Assign new labels
            for sub_lab in np.unique(sub_labs):
                current_max_label += 1
                mask = sub_labs == sub_lab
                article_labels[idxs[mask]] = current_max_label
    
    return article_labels


def visualize_clusters(X, labels=None, n_neighbors=15, min_dist=0.1, seed=42):
    """UMAP projection for visualization"""
    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=2,
        random_state=seed,
    )
    embedding_2d = reducer.fit_transform(X)
    return embedding_2d


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return vectors / norms


def main():
    parser = argparse.ArgumentParser(description="Cluster keyword embeddings and visualize results.")
    parser.add_argument("--input_csv", type=str, default="./data/ahref_deduplicated.csv",
                        help="CSV containing Keyword/Volume/Embedding columns.")
    parser.add_argument("--output_csv", type=str, default="./data/ahref_clustered.csv",
                        help="Output CSV with cluster labels and 2D coordinates.")
    parser.add_argument("--plot_file", type=str, default="./data/clusters.png",
                        help="Output plot image (PNG).")
    parser.add_argument("--parent_threshold", type=float, default=0.73,
                        help="Cosine similarity threshold for parent clustering.")
    parser.add_argument("--sub_threshold", type=float, default=0.78,
                        help="Cosine similarity threshold for subclustering large parents.")
    parser.add_argument("--max_parent_size", type=int, default=50,
                        help="Parents larger than this are subclustered.")
    parser.add_argument("--knn", type=int, default=10,
                        help="k for kNN graph construction.")
    parser.add_argument("--umap_neighbors", type=int, default=15,
                        help="UMAP n_neighbors.")
    parser.add_argument("--umap_min_dist", type=float, default=0.1,
                        help="UMAP min_dist.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for UMAP.")
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    if 'Embedding' not in df.columns:
        raise ValueError("Input CSV must contain an 'Embedding' column.")

    # Safer than eval(); handles embeddings stored as a Python list string.
    embeddings = df['Embedding'].apply(lambda s: ast.literal_eval(s) if isinstance(s, str) else s)
    X = np.vstack(embeddings.to_numpy())
    X = l2_normalize(X.astype(np.float32, copy=False))

    parent_labels = parent_clustering(X, threshold=args.parent_threshold, n_neighbors=args.knn)
    labels = subcluster_if_large(
        X,
        parent_labels,
        max_size=args.max_parent_size,
        sub_threshold=args.sub_threshold,
        n_neighbors=args.knn,
    )
    coords = visualize_clusters(
        X,
        labels,
        n_neighbors=args.umap_neighbors,
        min_dist=args.umap_min_dist,
        seed=args.seed,
    )

    df['ParentCluster'] = parent_labels
    df['Cluster'] = labels
    df.to_csv(args.output_csv, index=False)

    plt.figure(figsize=(10, 8))
    plt.scatter(coords[:, 0], coords[:, 1], c=df['Cluster'], s=8, cmap='tab20', alpha=0.8, linewidths=0)
    plt.title('Keyword Clusters (UMAP)')
    plt.xlabel('UMAP1')
    plt.ylabel('UMAP2')
    plt.tight_layout()
    plt.savefig(args.plot_file, dpi=200)

    print(f"Wrote clustered CSV: {args.output_csv}")
    print(f"Wrote plot: {args.plot_file}")


if __name__ == "__main__":
    main()
