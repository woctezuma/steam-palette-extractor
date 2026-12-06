def trim_popular_appids(popular_appids, params):
    """Trim the list of popular app IDs to the maximum specified in params.

    Args:
        popular_appids: List of app IDs.
        params: Parameter dictionary containing max_num_popular_app_ids.

    Returns:
        Trimmed list of app IDs.
    """
    max_num_popular_app_ids = int(
        min(
            len(popular_appids),
            max(
                0,
                params["max_num_popular_app_ids"],
            ),
        ),
    )

    return popular_appids[:max_num_popular_app_ids]
