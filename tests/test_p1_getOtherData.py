import ast
import json
from pathlib import Path

import geopandas as gpd
import pytest
import requests
from shapely.geometry import Point

import osmnetfusion.p1_getOtherData as p1


def _nodes(node_ids, coordinates=None):
    if coordinates is None:
        coordinates = [(index, index) for index in range(len(node_ids))]
    return gpd.GeoDataFrame(
        {
            "x": [coordinate[0] for coordinate in coordinates],
            "y": [coordinate[1] for coordinate in coordinates],
        },
        geometry=[Point(x, y) for x, y in coordinates],
        index=node_ids,
        crs="EPSG:4326",
    )


def _write_elevations(filepath, nodes):
    records = [{"idx": node_id, "elevation": 100} for node_id in nodes.index]
    Path(filepath).write_text(repr(records), encoding="utf-8")
    return records


def test_existing_elevations_are_registered_and_reused(tmp_path, monkeypatch):
    network_file = tmp_path / "network.gpkg"
    output_file = tmp_path / "elevations.json"
    metadata_file = tmp_path / "metadata.json"
    nodes = _nodes([101, 202])
    _write_elevations(output_file, nodes)

    p1._run_cached_elevation(network_file, output_file, metadata_file, nodes)

    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    entry = metadata["datasets"]["elevation"]
    assert entry["status"] == "complete"
    assert entry["identity"]["network"]["node_count"] == 2
    assert entry["identity"]["network"]["bounds"] == [0.0, 0.0, 1.0, 1.0]
    assert "size_bytes" not in entry
    assert "created_at" not in entry

    def fail_if_regenerated(*args, **kwargs):
        pytest.fail("matching elevation cache should not be regenerated")

    monkeypatch.setattr(p1, "generate_elevation_file", fail_if_regenerated)
    p1._run_cached_elevation(network_file, output_file, metadata_file, nodes)


def test_changed_network_nodes_regenerate_elevations(tmp_path, monkeypatch):
    network_file = tmp_path / "network.gpkg"
    output_file = tmp_path / "elevations.json"
    metadata_file = tmp_path / "metadata.json"
    old_nodes = _nodes([101, 202])
    new_nodes = _nodes([303, 404], [(10, 10), (11, 11)])
    _write_elevations(output_file, old_nodes)
    p1._run_cached_elevation(network_file, output_file, metadata_file, old_nodes)

    calls = []

    def generate(input_file, temporary_output, nodes, existing_records=None):
        calls.append(input_file)
        return _write_elevations(temporary_output, nodes)

    monkeypatch.setattr(p1, "generate_elevation_file", generate)
    p1._run_cached_elevation(network_file, output_file, metadata_file, new_nodes)

    assert calls == [network_file]
    saved_records = ast.literal_eval(output_file.read_text(encoding="utf-8"))
    assert [record["idx"] for record in saved_records] == [303, 404]
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    assert metadata["datasets"]["elevation"]["identity"]["network"]["bounds"] == [
        10.0,
        10.0,
        11.0,
        11.0,
    ]


def test_failed_elevation_batch_is_cached_partial_and_retried(tmp_path, monkeypatch):
    network_file = tmp_path / "network.gpkg"
    network_file.write_text("test network", encoding="utf-8")
    output_file = tmp_path / "elevations.json"
    metadata_file = tmp_path / "metadata.json"
    nodes = _nodes(
        list(range(2001)),
        [(index, index) for index in range(2001)],
    )
    request_sizes = []

    def fail_second_batch(locations):
        request_sizes.append(len(locations))
        if len(request_sizes) == 1:
            return [{"elevation": 75} for _ in locations]
        raise requests.ConnectionError("service unavailable")

    monkeypatch.setattr(p1, "get_elevation", fail_second_batch)
    monkeypatch.setattr(p1.time, "sleep", lambda _: None)
    p1._run_cached_elevation(network_file, output_file, metadata_file, nodes)

    records = ast.literal_eval(output_file.read_text(encoding="utf-8"))
    assert len(records) == 2001
    assert all(record["elevation"] == 75 for record in records[:2000])
    assert records[-1] == {"idx": 2000, "elevation": None}
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    assert metadata["datasets"]["elevation"]["status"] == "partial"
    assert metadata["datasets"]["elevation"]["missing_node_count"] == 1
    assert request_sizes == [2000, 1]

    def retry_missing_nodes(locations):
        request_sizes.append(len(locations))
        return [{"elevation": 88} for _ in locations]

    monkeypatch.setattr(p1, "get_elevation", retry_missing_nodes)
    p1._run_cached_elevation(network_file, output_file, metadata_file, nodes)

    records = ast.literal_eval(output_file.read_text(encoding="utf-8"))
    assert records[0]["elevation"] == 75
    assert records[-1] == {"idx": 2000, "elevation": 88}
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    assert metadata["datasets"]["elevation"]["status"] == "complete"
    assert request_sizes == [2000, 1, 1]
