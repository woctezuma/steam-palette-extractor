from pathlib import Path

from src.constants import IMG_NAME


def get_image_url(app_id: str, img_name: str = IMG_NAME) -> str:
    """Construct a Steam CDN URL for a game's capsule image.

    Args:
        app_id: Steam app ID.
        img_name: Image filename on the CDN.

    Returns:
        Full CDN URL.
    """
    return f"https://cdn.cloudflare.steamstatic.com/steam/apps/{app_id}/{img_name}"


def write_to_text_file(
    app_ids: list[str],
    fname: str,
    img_name: str = IMG_NAME,
) -> None:
    """Write Steam CDN image URLs to a text file, one per line.

    Args:
        app_ids: List of Steam app IDs.
        fname: Output file path.
        img_name: Image filename on the CDN.
    """
    with Path(fname).open("w", encoding="utf-8") as f:
        for app_id in app_ids:
            url = get_image_url(app_id, img_name)
            f.write(f"{url}\n")
