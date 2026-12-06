import torch

from src.distance_utils import (
    get_ground_truth_ranks,
    get_most_similar_app_ids,
)
from src.image_utils import prepare_image
from src.palette_utils import compute_distance_between_palettes
from src.url_utils import from_gift_to_egs_url


def get_subset_of_pre_computed_data(
    pre_computed_palettes: torch.tensor,
    pre_computed_app_ids: list[str],
    test_app_ids: list[str],
) -> tuple[torch.tensor, list[str]]:
    """Extract a subset of pre-computed palettes and app IDs for given test app IDs.

    Args:
        pre_computed_palettes: Full tensor of pre-computed palettes.
        pre_computed_app_ids: Full list of app IDs.
        test_app_ids: List of app IDs to select.

    Returns:
        Tuple of (subset palettes tensor, subset app IDs list).
    """
    temporary_set = frozenset(test_app_ids)
    indices_subset = [
        i for i, app_id in enumerate(pre_computed_app_ids) if app_id in temporary_set
    ]

    app_ids_subset = [pre_computed_app_ids[i] for i in indices_subset]
    palettes_subset = pre_computed_palettes[indices_subset, :]

    return palettes_subset, app_ids_subset


def process_every_gift(
    egs_solutions: dict,
    pre_computed_palettes: torch.tensor,
    pre_computed_app_ids: list[str],
    test_app_ids: list[str],
    params: dict,
    verbose: bool = False,
) -> list[int | None]:
    """Process all gift wrappings and compute ground truth ranks.

    Args:
        egs_solutions: Dictionary with gift wrapping data.
        pre_computed_palettes: Pre-computed palettes for all games.
        pre_computed_app_ids: App IDs corresponding to pre-computed palettes.
        test_app_ids: Optional subset of app IDs to test against.
        params: Parameter dictionary.
        verbose: Whether to print progress.

    Returns:
        List of best ground truth ranks for each gift.
    """
    if test_app_ids:
        palettes_subset, app_ids_subset = get_subset_of_pre_computed_data(
            pre_computed_palettes,
            pre_computed_app_ids,
            test_app_ids,
        )
    else:
        palettes_subset = pre_computed_palettes
        app_ids_subset = pre_computed_app_ids

    gift_ranks = []
    for gift_index in range(len(egs_solutions["gift"])):
        gift = egs_solutions["gift"][gift_index]
        path_or_url = from_gift_to_egs_url(egs_solutions, gift)
        if verbose:
            print(f"{gift['index']}) {path_or_url}")

        reference_colors = prepare_image(
            path_or_url,
            params,
            verbose=verbose,
        )

        distances = compute_distance_between_palettes(
            reference_colors,
            palettes_subset,
            params,
        )

        most_similar_app_ids, _indices = get_most_similar_app_ids(
            distances,
            app_ids_subset,
            params["topk"],
        )

        ground_truth_ranks = get_ground_truth_ranks(
            gift["appids"],
            most_similar_app_ids,
            verbose,
        )
        gift_rank = min(ground_truth_ranks) if ground_truth_ranks else None

        gift_ranks.append(gift_rank)

    return gift_ranks
