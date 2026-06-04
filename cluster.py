#!/usr/bin/env python3

from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import argparse
import numpy as np
import wordninja


def load_words(filename: str) -> list[str]:
    with open(filename, "r", encoding="utf-8") as f:
        words = [line.strip() for line in f if line.strip()]

    words = [w for w in words if len(w) == 15]

    if not words:
        raise ValueError("No 15-letter words found.")

    words = [split_compound(w) for w in words]

    return words


def split_compound(word: str) -> str:
    pieces = wordninja.split(word)

    # wordninja lowercases its output, so reconstruct from the original
    # characters using the length of each piece to preserve the casing.
    if sum(len(p) for p in pieces) != len(word):
        return word

    result = []
    pos = 0
    for piece in pieces:
        result.append(word[pos:pos + len(piece)])
        pos += len(piece)

    return " ".join(result)


def cluster_words(words: list[str], num_clusters: int):
    model = SentenceTransformer("all-MiniLM-L6-v2")

    embeddings = model.encode(
        words,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    kmeans = KMeans(
        n_clusters=num_clusters,
        random_state=42,
        n_init="auto"
    )

    labels = kmeans.fit_predict(embeddings)

    return labels, embeddings


def print_clusters(words: list[str], labels, embeddings, output_file: str):
    labels = np.asarray(labels)
    cluster_summaries = []

    with open(output_file, "w", encoding="utf-8") as f:
        for label in sorted(set(labels)):
            sorted_indices = get_cluster_indices_by_distance(
                label,
                labels,
                embeddings
            )
            center_word = words[sorted_indices[0]]
            cluster_summaries.append((center_word, len(sorted_indices)))
            f.write(f"\nCluster {label} ({center_word}):\n")
            f.write("-" * 30 + "\n")
            for index in sorted_indices:
                f.write(words[index] + "\n")

        f.write("\nCluster sizes:\n")
        f.write("-" * 30 + "\n")
        for center_word, size in sorted(
            cluster_summaries,
            key=lambda item: (-item[1], item[0])
        ):
            f.write(f"{center_word}: {size}\n")


def get_cluster_indices_by_distance(label, labels, embeddings):
    member_indices = np.where(labels == label)[0]
    member_embeddings = embeddings[member_indices]

    centroid = member_embeddings.mean(axis=0)
    distances = np.linalg.norm(member_embeddings - centroid, axis=1)

    return member_indices[np.argsort(distances)]


def main():
    parser = argparse.ArgumentParser(
        description="Cluster 15-letter words by semantic similarity."
    )

    parser.add_argument(
        "filename",
        nargs="?",
        default="/home/saspeh/.local/share/crossword/words.txt",
        help="Text file containing one word per line"
    )

    parser.add_argument(
        "-k",
        "--clusters",
        type=int,
        default=1000,
        help="Number of clusters"
    )

    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output file for the clusters"
    )

    args = parser.parse_args()

    words = load_words(args.filename)
    output_file = args.output or f"clusters{args.clusters}.txt"

    if args.clusters > len(words):
        raise ValueError("Number of clusters cannot exceed number of words.")

    labels, embeddings = cluster_words(words, args.clusters)

    print_clusters(words, labels, embeddings, output_file)

    if len(set(labels)) > 1 and len(words) > args.clusters:
        score = silhouette_score(embeddings, labels)
        print(f"\nSilhouette score: {score:.3f}")


if __name__ == "__main__":
    main()
