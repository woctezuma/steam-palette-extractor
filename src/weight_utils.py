import torch


def scale_indices(indices, num_elements):
    """Scale indices to the range [0, 1].

    Args:
        indices: Tensor of indices to scale.
        num_elements: Total number of elements.

    Returns:
        Tensor of scaled indices in [0, 1].
    """
    return indices / (num_elements - 1)


def normalize_weights(weights, dim=-1):
    """Normalize weights so they sum to 1 along the given dimension.

    Args:
        weights: Tensor of weights to normalize.
        dim: Dimension along which to normalize.

    Returns:
        Normalized weights tensor.
    """
    return weights / torch.linalg.vector_norm(weights, ord=0, dim=dim, keepdim=True)


def to_weights(indices, factor):
    """Compute exponential weights from indices and a factor.

    Args:
        indices: Tensor of indices.
        factor: Exponential scaling factor.

    Returns:
        Tensor of weights computed as exp(factor * indices).
    """
    return torch.exp(factor * indices)


def to_weights_wrapper(indices, factor, num_elements):
    """Compute weights from raw indices by first normalizing them to [0, 1].

    Args:
        indices: Raw indices tensor.
        factor: Exponential scaling factor.
        num_elements: Total number of elements.

    Returns:
        Tensor of weights.
    """
    normalized_indices = scale_indices(indices, num_elements)

    return to_weights(
        normalized_indices,
        factor,
    )


def to_weights_target(indices_target, params, num_elements):
    """Compute target weights based on target palette indices.

    Args:
        indices_target: Indices in the target palette.
        params: Parameter dictionary containing factor_target.
        num_elements: Total number of elements.

    Returns:
        Tensor of target weights.
    """
    return to_weights_wrapper(indices_target, params["factor_target"], num_elements)


def to_weights_source(indices_source, params, num_elements):
    """Compute normalized source weights based on source palette indices.

    Args:
        indices_source: Indices in the source palette.
        params: Parameter dictionary containing factor_source.
        num_elements: Total number of elements.

    Returns:
        Normalized tensor of source weights that sum to 1.
    """
    rank_weights_source = to_weights_wrapper(
        indices_source,
        params["factor_source"],
        num_elements,
    )
    return normalize_weights(rank_weights_source)


def to_weights_delta(indices_target, indices_source, params, num_elements):
    """Compute ramp weights based on the difference between target and source indices.

    Args:
        indices_target: Indices in the target palette.
        indices_source: Indices in the source palette.
        params: Parameter dictionary containing factor_ramp and thresholds.
        num_elements: Total number of elements.

    Returns:
        Tensor of ramp weights.
    """
    delta_indices = indices_target - indices_source

    normalized_delta_indices = scale_indices(delta_indices, num_elements)

    threshold = params.get("low_threshold_ramp")
    if threshold is not None:
        normalized_delta_indices[normalized_delta_indices < threshold] = threshold

    threshold = params.get("high_threshold_ramp")
    if threshold is not None:
        normalized_delta_indices[normalized_delta_indices > threshold] = threshold

    return to_weights(
        normalized_delta_indices,
        params["factor_ramp"],
    )


def adjust_pairwise_distances(pairwise_distances, params):
    """Apply ramp weights to pairwise color distances.

    Args:
        pairwise_distances: Tensor of pairwise distances between colors.
        params: Parameter dictionary.

    Returns:
        Weighted pairwise distances tensor.
    """
    num_rows = pairwise_distances.size()[-2]
    num_columns = pairwise_distances.size()[-1]
    num_elements = max(num_rows, num_columns)

    indices_rows = torch.tensor(range(num_rows)).unsqueeze(1)
    indices_columns = torch.tensor(range(num_columns)).unsqueeze(0)

    ramp_weights = to_weights_delta(
        indices_rows,
        indices_columns,
        params,
        num_elements,
    )

    return ramp_weights * pairwise_distances
