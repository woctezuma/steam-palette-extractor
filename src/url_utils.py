def to_steam_url(egs_solutions: dict, app_id: str) -> str:
    """Construct a Steam CDN URL for a given app ID.

    Args:
        egs_solutions: Dictionary containing URL templates.
        app_id: Steam app ID.

    Returns:
        Full Steam CDN URL.
    """
    elements = egs_solutions["image"]["steam"]
    return f"{elements['url']}{app_id}{elements['suffix']}"


def to_egs_url(egs_solutions: dict, index: int, md5: str) -> str:
    """Construct an Epic Games Store URL for a gift wrapping image.

    Args:
        egs_solutions: Dictionary containing URL templates.
        index: Gift index (determines keyword variant).
        md5: MD5 hash of the image.

    Returns:
        Full EGS URL.
    """
    elements = egs_solutions["image"]["egs"]
    keyword = elements["keyword"][0] if index == 1 else elements["keyword"][1]
    return f"{elements['url']}{index}{keyword}{elements['resolution']}{md5}"


def from_gift_to_steam_url(
    egs_solutions: dict,
    gift: dict,
    app_id_index: int = 0,
) -> str:
    """Get the Steam URL for a game associated with a gift wrapping.

    Args:
        egs_solutions: Dictionary containing URL templates.
        gift: Gift dictionary with appids.
        app_id_index: Index into the gift's appids list.

    Returns:
        Steam CDN URL for the game.
    """
    app_id = gift["appids"][app_id_index]
    return to_steam_url(egs_solutions, app_id)


def from_gift_to_egs_url(egs_solutions: dict, gift: dict) -> str:
    """Get the EGS URL for a gift wrapping image.

    Args:
        egs_solutions: Dictionary containing URL templates.
        gift: Gift dictionary with index and md5.

    Returns:
        EGS URL for the gift wrapping image.
    """
    index = gift["index"]
    md5 = gift["md5"]
    return to_egs_url(egs_solutions, index, md5)
