import torch


def get_most_similar_app_ids(
    distances: torch.tensor,
    pre_computed_app_ids: list[str],
    topk: int = 0,
) -> tuple[list[str], list[int]]:
    """Get the app IDs with the smallest distances to the reference palette.

    Args:
        distances: Tensor of distances between the reference and target palettes.
        pre_computed_app_ids: List of app IDs corresponding to the distances.
        topk: Number of top results to return. If 0, return all sorted.

    Returns:
        Tuple of (list of app IDs sorted by distance, list of indices).
    """
    if topk > 0:
        topk = min(len(distances), int(topk))
        indices = torch.topk(distances, k=topk, largest=False).indices
    else:
        indices = torch.argsort(distances)
    return [pre_computed_app_ids[i] for i in indices], indices


def get_ground_truth_rank(
    ground_truth_app_id: int | None,
    most_similar_app_ids: list[str],
    verbose=True,
) -> int | None:
    """Find the rank of the ground truth app ID in the list of similar app IDs.

    Args:
        ground_truth_app_id: The app ID to look for.
        most_similar_app_ids: Ordered list of app IDs by similarity.
        verbose: Whether to print the result.

    Returns:
        The 1-based rank if found, None otherwise.
    """
    if ground_truth_app_id:
        try:
            rank = 1 + most_similar_app_ids.index(str(ground_truth_app_id))
            if verbose:
                print(
                    f"Ground truth (appID = {ground_truth_app_id}) is ranked n\u00b0{rank}.",
                )
        except ValueError:
            rank = None
            if verbose:
                print(
                    f"Ground truth (appID = {ground_truth_app_id}) is not ranked.",
                )
    else:
        rank = None

    return rank


def get_ground_truth_ranks(
    ground_truth_app_ids: list[int | None],
    most_similar_app_ids: list[str],
    verbose=True,
) -> list[int]:
    """Find the ranks of multiple ground truth app IDs.

    Args:
        ground_truth_app_ids: List of app IDs to look for.
        most_similar_app_ids: Ordered list of app IDs by similarity.
        verbose: Whether to print results.

    Returns:
        List of 1-based ranks for found app IDs.
    """
    ground_truth_ranks = []
    for app_id in ground_truth_app_ids:
        rank = get_ground_truth_rank(app_id, most_similar_app_ids, verbose)

        if rank:
            ground_truth_ranks.append(rank)

    return ground_truth_ranks
