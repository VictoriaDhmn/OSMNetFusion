import pytest

from osmnetfusion.osm_utils import normalize_osm_date


def test_normalize_osm_date_accepts_date_only_value():
    assert normalize_osm_date("2023-01-01") == "2023-01-01T00:00:00Z"


def test_normalize_osm_date_converts_timezone_to_utc():
    assert normalize_osm_date("2023-01-01T01:00:00+01:00") == "2023-01-01T00:00:00Z"


def test_normalize_osm_date_rejects_invalid_value():
    with pytest.raises(ValueError, match="ISO 8601"):
        normalize_osm_date("not-a-date")
