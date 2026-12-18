"""
Script for importing data from non-osm sources
- generate_elevation_file: get elevation data from Open Elevation API

Inputs:
- configFile.py: configuration file with all values
    - version: version of the project
    - city_info: dictionary with city information
    - p1_result_filepath: filepath for geopackage file with the osm network
    - elev_filepath: filepath for elevation data
Outputs:
- elevation data (saved to elev_filepath)
"""
# %%

#######################################
import pandas as pd
import geopandas as gpd
import requests
import re
import os
import os.path
import time
import ast
import json
import tempfile
import math

# FUNCTIONS #############################################################################

def _elevation_identity(input_file, gdf_nodes):
    """Build the cache identity for a network's elevation data """
    return {
        "provider": "open-elevation",
        "network": {
            "file": os.path.basename(input_file),
            "crs": str(gdf_nodes.crs),
            "node_count": len(gdf_nodes),
            "bounds": [round(float(value), 7) for value in gdf_nodes.total_bounds],
        },
    }


def _load_elevation_manifest(filepath):
    """Load and validate the elevation cache manifest """
    try:
        with open(filepath, "r", encoding="utf-8") as manifest_file:
            manifest = json.load(manifest_file)
    except FileNotFoundError:
        return {"schema_version": 1, "datasets": {}}

    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != 1
        or not isinstance(manifest.get("datasets"), dict)
    ):
        raise ValueError(f"Invalid elevation metadata file: {filepath}")
    return manifest


def _write_elevation_manifest(filepath, manifest):
    """Write the elevation cache manifest """
    directory = os.path.dirname(filepath) or "."
    os.makedirs(directory, exist_ok=True)
    temporary_filepath = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=directory,
            prefix=".elevation-metadata-",
            suffix=".tmp",
            delete=False,
        ) as manifest_file:
            temporary_filepath = manifest_file.name
            json.dump(manifest, manifest_file, indent=2, sort_keys=True)
            manifest_file.write("\n")
        os.replace(temporary_filepath, filepath)
    finally:
        if temporary_filepath and os.path.exists(temporary_filepath):
            os.remove(temporary_filepath)


def _load_elevation_records(filepath):
    """Load and validate cached elevation records."""
    if not os.path.isfile(filepath):
        return None

    try:
        with open(filepath, "r", encoding="utf-8") as elevation_file:
            records = ast.literal_eval(elevation_file.read())
    except (OSError, SyntaxError, ValueError) as error:
        print(f"Cannot reuse elevation data in {filepath}: {error}")
        return None

    if not isinstance(records, list) or not all(
        isinstance(record, dict)
        and "idx" in record
        and "elevation" in record
        and (
            record["elevation"] is None
            or isinstance(record["elevation"], (int, float))
        )
        for record in records
    ):
        return None
    return records


def _elevation_records_match_nodes(records, gdf_nodes):
    """Check whether cached elevation records match the network's nodes."""
    if records is None:
        return False
    cached_indices = [record["idx"] for record in records]
    network_indices = list(gdf_nodes.index)
    return (
        len(cached_indices) == len(network_indices)
        and set(cached_indices) == set(network_indices)
    )


def _missing_elevation_indices(records):
    """Return node indices with missing or invalid elevations."""
    return {
        record["idx"]
        for record in records
        if record["elevation"] is None
        or not math.isfinite(float(record["elevation"]))
    }


def _elevation_manifest_entry(identity, output_file, records):
    """Build manifest metadata for complete or partial elevation data."""
    missing_count = len(_missing_elevation_indices(records))
    entry = {
        "status": "partial" if missing_count else "complete",
        "identity": identity,
        "file": os.path.basename(output_file),
    }
    if missing_count:
        entry["missing_node_count"] = missing_count
    return entry


def _run_cached_elevation(input_file, output_file, manifest_filepath, gdf_nodes):
    """Reuse cached elevations and retry only nodes still missing values."""
    identity = _elevation_identity(input_file, gdf_nodes)
    manifest = _load_elevation_manifest(manifest_filepath)
    entry = manifest["datasets"].get("elevation")
    cached_records = _load_elevation_records(output_file)
    cache_matches = (
        entry
        and entry.get("status") in {"complete", "partial"}
        and entry.get("identity") == identity
        and entry.get("file") == os.path.basename(output_file)
        and _elevation_records_match_nodes(cached_records, gdf_nodes)
    )

    if cache_matches:
        missing_indices = _missing_elevation_indices(cached_records)
        if not missing_indices:
            if entry["status"] != "complete":
                manifest["datasets"]["elevation"] = _elevation_manifest_entry(
                    identity, output_file, cached_records
                )
                _write_elevation_manifest(manifest_filepath, manifest)
            print(f"Using cached elevation data: {output_file}")
            return
        print(f"Retrying elevation for {len(missing_indices)} previously missing nodes")
    elif entry is None and _elevation_records_match_nodes(cached_records, gdf_nodes):
        missing_indices = _missing_elevation_indices(cached_records)
        manifest["datasets"]["elevation"] = _elevation_manifest_entry(
            identity, output_file, cached_records
        )
        _write_elevation_manifest(manifest_filepath, manifest)
        if not missing_indices:
            print(f"Registered existing elevation data in metadata: {output_file}")
            return
        print(f"Registered partial elevation data; retrying {len(missing_indices)} missing nodes")
    else:
        cached_records = None

    output_directory = os.path.dirname(output_file) or "."
    os.makedirs(output_directory, exist_ok=True)
    temporary_filepath = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output_directory,
            prefix=f".{os.path.basename(output_file)}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_filepath = temporary_file.name

        updated_records = generate_elevation_file(
            input_file, temporary_filepath, gdf_nodes, cached_records
        )
        if not _elevation_records_match_nodes(updated_records, gdf_nodes):
            raise RuntimeError(
                f"Generated elevation data does not match the network nodes in {input_file}"
            )

        os.replace(temporary_filepath, output_file)
        manifest["datasets"]["elevation"] = _elevation_manifest_entry(
            identity, output_file, updated_records
        )
        _write_elevation_manifest(manifest_filepath, manifest)
    finally:
        if temporary_filepath and os.path.exists(temporary_filepath):
            os.remove(temporary_filepath)


def get_elevation(location):
    """
    Extracts elevation von Open Elavation API for all nodes
    Because of limitation, data is requested in packages of 2000 nodes
    Args:
        @location
    Returns:
        elevation in the provided location
    """
    url = f'https://api.open-elevation.com/api/v1/lookup?'
    if location:
        r = requests.post(url, json={'locations': location}, timeout=30)
        r.raise_for_status()
        print(r)
        try:
            response_data = r.json()
        except ValueError as error:
            raise ValueError("Open Elevation returned invalid JSON") from error
        if not isinstance(response_data, dict):
            raise ValueError("Open Elevation returned an invalid response")
        results = response_data.get("results")
        if not isinstance(results, list) or len(results) != len(location):
            raise ValueError("Open Elevation returned an unexpected number of results")
        if any(
            not isinstance(result, dict)
            or "elevation" not in result
            or (
                result["elevation"] is not None
                and not isinstance(result["elevation"], (int, float))
            )
            for result in results
        ):
            raise ValueError("Open Elevation returned invalid elevation values")
        return results
    return []


def generate_elevation_file(
    input_file, output_file, gdf_nodes_bike=None, existing_records=None
):
    """
    Extracts elevation data from Open Elevation API
    Args:
        @input_file, default:"./output_data/Munich/osmnx/bike_network_osmnx_TEST.gpkg" generated by  p1_getOSMNetwork.py
        @output_file, default:"./output_data/Munich/add_data/elevations.json"
    """
    if not os.path.isfile(input_file):
        raise ValueError('Input file {} doesn''t exist. Use p1_getOSMNetwork.py to generate it.'.format(input_file))
    # os.path.isfile(fname) # checks if file exists
    # raise ValueError('A very specific bad thing happened.')
    # gdf_edges_bike = gpd.read_file(input_file, layer='edges')
    if gdf_nodes_bike is None:
        gdf_nodes_bike = gpd.read_file(input_file, layer='nodes')
    if gdf_nodes_bike is None or len(gdf_nodes_bike) == 0:
        raise ValueError('Input file {} is empty. Use p1_getOSMNetwork.py to generate it.'.format(input_file))
    elevations = {node_id: None for node_id in gdf_nodes_bike.index}
    if existing_records is not None:
        elevations.update(
            {
                record["idx"]: record["elevation"]
                for record in existing_records
                if record["idx"] in elevations
            }
        )

    nodes_to_fetch = [
        node for node in gdf_nodes_bike.itertuples()
        if elevations[node.Index] is None
        or not math.isfinite(float(elevations[node.Index]))
    ]
    for batch_start in range(0, len(nodes_to_fetch), 2000):
        batch_nodes = nodes_to_fetch[batch_start:batch_start + 2000]
        locations = [
            {"latitude": node.y, "longitude": node.x}
            for node in batch_nodes
        ]
        try:
            results = get_elevation(locations)
        except (requests.RequestException, ValueError) as error:
            print(
                f"Warning: elevation request failed for {len(batch_nodes)} nodes; "
                f"they will remain missing. {error}"
            )
        else:
            for node, result in zip(batch_nodes, results):
                value = result["elevation"]
                if value is not None and not math.isfinite(float(value)):
                    value = None
                elevations[node.Index] = value

        if batch_start + 2000 < len(nodes_to_fetch):
            time.sleep(1)

    records = [
        {"idx": node_id, "elevation": elevations[node_id]}
        for node_id in gdf_nodes_bike.index
    ]
    # Write elevation in json-File
    output_directory = os.path.dirname(output_file)
    if output_directory and not os.path.exists(output_directory):
        os.makedirs(output_directory)
    with open(output_file, 'w') as fp:
        fp.write(str(records))
    print("{} rows of elevation data written to file {}".format(len(records), output_file))
    return records


def main(configFile, elevation=True):
    p1_result_fp = configFile.p1_result_filepath
    elev_fp = configFile.elev_filepath

    if elevation:
        if not os.path.isfile(p1_result_fp):
            raise ValueError(
                f"Input file {p1_result_fp} doesn't exist. Use p1_getOSMNetwork.py to generate it."
            )
        gdf_nodes = gpd.read_file(p1_result_fp, layer="nodes")
        if gdf_nodes is None or len(gdf_nodes) == 0:
            raise ValueError(
                f"Input file {p1_result_fp} is empty. Use p1_getOSMNetwork.py to generate it."
            )
        manifest_filepath = os.path.join(os.path.dirname(elev_fp) or ".", "metadata.json")
        _run_cached_elevation(p1_result_fp, elev_fp, manifest_filepath, gdf_nodes)
    
if __name__ == "__main__":
    main()


############################################
# Notes
############################################

# TODO: add cycle path width generation from .shp (in a different location currently)


