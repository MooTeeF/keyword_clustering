import argparse
import numpy as np
import pandas as pd


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
     """L2 normalize the given vectors."""
     norms = np.linalg.norm(vectors, axis=1, keepdims=True)
     return vectors / norms


def batched_cosine_similarity(vectors: np.ndarray, batch_size: int = 1000) -> np.ndarray:
    """Compute cosine similarity matrix in batches to handle large datasets."""
    vectors = l2_normalize(vectors)
    n = vectors.shape[0]
    similarity_matrix = np.zeros((n, n), dtype=np.float32)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        similarity_matrix[start:end] = np.dot(vectors[start:end], vectors.T)

    return similarity_matrix


def build_similarity_graph(similarity_matrix: np.ndarray, threshold: float) -> np.ndarray:
    """Build a similarity graph where edges exist between nodes with similarity above the threshold."""
    adjacency_matrix = (similarity_matrix >= threshold).astype(int)
    return adjacency_matrix


def find_connected_components(adjacency_matrix: np.ndarray) -> list[list[int]]:
    """Find connected components in the similarity graph using DFS."""
    n = adjacency_matrix.shape[0]
    visited = [False] * n
    components = []

    def dfs(node: int, component: list[int]):
        visited[node] = True
        component.append(node)
        for neighbor in range(n):
            if adjacency_matrix[node][neighbor] == 1 and not visited[neighbor]:
                dfs(neighbor, component)

    for i in range(n):
        if not visited[i]:
            component = []
            dfs(i, component)
            components.append(component)

    return components


def find_component_highest_volume_keyword_idxs(df: pd.DataFrame, component: list[int]) -> int:
    """Find the keyword with the highest volume in the given component."""
    sub_df = df.iloc[component]
    max_volume_idx = sub_df['Volume'].idxmax()
    return max_volume_idx


def consolidate_volumes(df: pd.DataFrame, components: list[list[int]], deduplicated_keyword_idxs: list[int]) -> pd.DataFrame:
    """Create a new DataFrame with deduplicated keywords and their total volumes."""
    dedup_data = []
    for idx, component in zip(deduplicated_keyword_idxs, components):
        total_volume = df.iloc[component]['Volume'].sum()
        data = dict(df.iloc[idx])
        data['Volume'] = total_volume
        dedup_data.append(data)
    return pd.DataFrame(dedup_data)


def main():
    parser = argparse.ArgumentParser(description="Similarity Deduplication.")
    parser.add_argument("--input_csv", type=str,
                        help="Path to the input CSV file containing embeddings.",
                        default="./data/ahref_with_embeddings.csv")
    parser.add_argument("--output_csv", type=str,
                        help="Path to the output CSV file to save deduplicated keywords.",
                        default="./data/ahref_deduplicated.csv")
    parser.add_argument("--similarity_threshold", type=float,
                        help="Cosine similarity threshold for deduplication.",
                        default=0.95)
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    df['Volume'] = pd.to_numeric(df['Volume'], errors='coerce').fillna(0)
    embeddings = np.vstack(df['Embedding'].apply(eval).to_numpy())
    similarity_matrix = batched_cosine_similarity(embeddings, batch_size=1000)
    print(f"Computed similarity matrix with shape {similarity_matrix.shape}.")
    adjacency_matrix = build_similarity_graph(similarity_matrix, args.similarity_threshold)
    print(f"Built adjacency matrix.")
    components = find_connected_components(adjacency_matrix)
    print(f"Found {len(components)} connected components.")
    deduplicated_keyword_idxs = [
        find_component_highest_volume_keyword_idxs(df, component)
        for component in components
    ]
    dedup_df = consolidate_volumes(df, components, deduplicated_keyword_idxs)
    dedup_df.to_csv(args.output_csv, index=False)
    print(f"Deduplicated keywords written to {args.output_csv}")


if __name__ == "__main__":
    main()
