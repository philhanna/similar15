#!/usr/bin/env python3

from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import argparse
import numpy as np
import wordninja


def split_compound(word: str) -> str:
    """Split a run-together compound word into space-separated tokens.

    Uses ``wordninja`` to infer word boundaries (e.g. ``"breakfasttime"``
    becomes ``"breakfast time"``). Because ``wordninja`` lowercases its
    output, the original word's characters are sliced back in using the
    length of each inferred piece, preserving the source casing.

    If the inferred pieces do not account for every character of the
    original word (a sign the split is unreliable), the original word is
    returned unchanged.

    Args:
        word: The word to split, possibly a concatenation of several words.

    Returns:
        The word with inferred boundaries joined by single spaces, or the
        original word if it could not be split cleanly.
    """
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


def load_words(filename: str) -> list[str]:
    """Load and preprocess 15-letter words from a text file.

    Reads the file one word per line, discards blank lines, and keeps only
    words that are exactly 15 characters long. Each surviving word is then
    passed through :func:`split_compound` so that run-together compounds are
    rendered as space-separated tokens for better semantic embedding.

    Args:
        filename: Path to a UTF-8 text file with one word per line.

    Returns:
        A list of (possibly space-split) 15-letter words.

    Raises:
        ValueError: If the file contains no 15-letter words.
    """
    with open(filename, "r", encoding="utf-8") as f:
        words = [line.strip() for line in f if line.strip()]

    words = [w for w in words if len(w) == 15]

    if not words:
        raise ValueError("No 15-letter words found.")

    words = [split_compound(w) for w in words]

    return words


def cluster_words(words: list[str], num_clusters: int):
    """Embed words and partition them into semantic clusters with K-means.

    Each word is encoded into a normalized sentence embedding using the
    ``all-MiniLM-L6-v2`` SentenceTransformer model, then grouped into
    ``num_clusters`` clusters via K-means. A fixed ``random_state`` makes the
    clustering reproducible across runs.

    Args:
        words: The words to cluster.
        num_clusters: The number of K-means clusters to form.

    Returns:
        A tuple ``(labels, embeddings)`` where ``labels`` is a NumPy array
        assigning each word to a cluster index, and ``embeddings`` is the
        2D array of normalized embedding vectors (one row per word).
    """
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


def get_cluster_indices_by_distance(label, labels, embeddings):
    """Order a cluster's members from most to least central.

    Computes the centroid of all embeddings assigned to ``label`` and sorts
    the cluster's members by their Euclidean distance to that centroid. The
    first returned index is therefore the cluster's most representative
    ("center") word.

    Args:
        label: The cluster label to extract members for.
        labels: Array of cluster labels, one per word.
        embeddings: 2D array of embedding vectors aligned with ``labels``.

    Returns:
        A NumPy array of word indices belonging to ``label``, sorted in
        ascending order of distance from the cluster centroid.
    """
    member_indices = np.where(labels == label)[0]
    member_embeddings = embeddings[member_indices]

    centroid = member_embeddings.mean(axis=0)
    distances = np.linalg.norm(member_embeddings - centroid, axis=1)

    return member_indices[np.argsort(distances)]


def print_clusters(words: list[str], labels, embeddings, output_file: str):
    """Write the clustered words to a file, grouped and ordered for reading.

    Clusters are written largest first (ties broken by ascending label).
    Within each cluster, words are ordered by centrality (see
    :func:`get_cluster_indices_by_distance`), and the most central word is
    used to label the cluster heading. Each cluster is preceded by a
    ``Cluster <label> (<center_word>):`` header and a separator line.

    Args:
        words: The words being clustered, indexed by position.
        labels: Array of cluster labels, one per word.
        embeddings: 2D array of embedding vectors aligned with ``words``.
        output_file: Path to the UTF-8 file to write the report to.
    """
    labels = np.asarray(labels)
    sorted_labels = sorted(
        set(labels),
        key=lambda label: (-np.count_nonzero(labels == label), label)
    )

    with open(output_file, "w", encoding="utf-8") as f:
        for label in sorted_labels:
            sorted_indices = get_cluster_indices_by_distance(
                label,
                labels,
                embeddings
            )
            center_word = words[sorted_indices[0]]
            f.write(f"\nCluster {label} ({center_word}):\n")
            f.write("-" * 30 + "\n")
            for index in sorted_indices:
                f.write(words[index] + "\n")


def main():
    """Command-line entry point for clustering 15-letter words.

    Parses command-line arguments (input filename, cluster count ``-k``, and
    optional output path ``-o``), loads and preprocesses the words, runs
    K-means clustering, and writes the grouped results to the output file
    (defaulting to ``clusters<k>.txt``). When there is more than one cluster
    and more words than clusters, the silhouette score is computed and
    printed as a measure of clustering quality.

    Raises:
        ValueError: If the requested number of clusters exceeds the number
            of available words.
    """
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
