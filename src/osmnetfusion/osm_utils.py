from datetime import datetime, timezone


def normalize_osm_date(value):
    """Return an OSM snapshot date in UTC ISO 8601 format."""
    if value is None:
        return None

    if not isinstance(value, str):
        raise TypeError("custom_OSM_date must be a string or None.")

    try:
        date = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(
            "custom_OSM_date must be YYYY-MM-DD or an ISO 8601 datetime."
        ) from exc

    if date.tzinfo is None:
        date = date.replace(tzinfo=timezone.utc)

    return date.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
