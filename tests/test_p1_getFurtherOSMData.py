import json
import pytest
import numpy as np
import geopandas as gpd
import pandas as pd
from shapely.geometry import Point, LineString, Polygon, box
from unittest.mock import patch, Mock, mock_open
import osmnx as ox
import overpy
import os
import tempfile
from pathlib import Path

import osmnetfusion.p1_getFurtherOSMData as p1


def _write_output(filepath):
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    Path(filepath).write_bytes(b"test output")


def _mock_config(tmp_path, custom_OSM_date=None, manual=False):
    output_dir = tmp_path / "regional_data" / "Munich" / "osmnx"
    output_dir.mkdir(parents=True, exist_ok=True)
    config = Mock()
    config.city_info = {"city": "Munich", "city_OSM": "Munich"}
    config.place = {"city": "Munich", "country": "Germany"}
    config.custom_OSM_date = custom_OSM_date
    config.manual_OSM_PT_query = manual
    config.manual_OSM_query_fp = str(tmp_path / "manual_query.osm")
    config.pt_stops_tags = {"route": "bus"}
    config.pt_stops_cols = ["name", "route"]
    config.pt_stops_filepath = str(output_dir / "osmnx_PTStops.gpkg")
    config.bike_amenities_tags = {"amenity": "bicycle_parking"}
    config.bike_amenities_cols = ["name", "amenity"]
    config.bike_amenities_filepath = str(output_dir / "osmnx_bicycle_amenities.gpkg")
    config.building_tags = {"building": "yes"}
    config.building_cols = ["name", "building"]
    config.building_filepath = str(output_dir / "osmnx_buildings.gpkg")
    config.green_landuse_tags = {"landuse": "grass"}
    config.green_landuse_cols = ["name", "landuse"]
    config.green_landuse_filepath = str(output_dir / "osmnx_landuse_leisure_natural.gpkg")
    config.retail_tags = {"shop": "supermarket"}
    config.retail_cols = ["name", "shop"]
    config.retail_filepath = str(output_dir / "osmnx_landuse_retail.gpkg")
    config.signals_tags = {"highway": "traffic_signals"}
    config.signals_cols = ["name", "highway"]
    config.signals_filepath = str(output_dir / "osmnx_traffic_signals.gpkg")
    return config


class TestGetCityBoundary:
    """Test cases for get_city_boundary function"""
    
    @patch('osmnetfusion.p1_getFurtherOSMData.ox.geocode_to_gdf')
    def test_get_city_boundary_success(self, mock_geocode_to_gdf):
        """Test successful city boundary retrieval"""
        # Mock GeoDataFrame with boundary data
        mock_gdf = gpd.GeoDataFrame({
            'geometry': [box(11.5, 48.1, 11.6, 48.2)],
            'name': ['Munich']
        }, crs='EPSG:4326')
        mock_geocode_to_gdf.return_value = mock_gdf
        
        place = "Munich, Germany"
        boundary = p1.get_city_boundary(place)
        
        # Check that geocode_to_gdf was called correctly
        mock_geocode_to_gdf.assert_called_once_with(place)
        
        # Check that boundary is a shapely geometry
        assert hasattr(boundary, 'bounds')
        assert boundary.bounds == (11.5, 48.1, 11.6, 48.2)
    
    @patch('osmnetfusion.p1_getFurtherOSMData.ox.geocode_to_gdf')
    def test_get_city_boundary_multiple_boundaries(self, mock_geocode_to_gdf):
        """Test handling when multiple boundaries are found"""
        # Mock GeoDataFrame with multiple boundaries
        mock_gdf = gpd.GeoDataFrame({
            'geometry': [box(11.5, 48.1, 11.6, 48.2), box(11.6, 48.2, 11.7, 48.3)],
            'name': ['Munich', 'Munich District']
        }, crs='EPSG:4326')
        mock_geocode_to_gdf.return_value = mock_gdf
        
        place = "Munich, Germany"
        boundary = p1.get_city_boundary(place)
        
        assert hasattr(boundary, 'bounds')
        assert boundary.bounds == (11.5, 48.1, 11.7, 48.3)


class TestGeneratePTStopsAndRouteFile:
    """Test cases for generate_pt_stops_and_route_file function"""
    
    @patch('osmnetfusion.p1_getFurtherOSMData.get_city_boundary')
    @patch('osmnetfusion.p1_getFurtherOSMData.overpy.Overpass')
    def test_generate_pt_stops_and_route_file_success(self, mock_overpass, mock_get_boundary):
        """Test successful PT stops and route file generation"""
        # Mock boundary
        mock_boundary = box(11.5, 48.1, 11.6, 48.2)
        mock_get_boundary.return_value = mock_boundary
        
        # Mock overpy result
        mock_api = Mock()
        mock_overpass.return_value = mock_api
        
        # Create mock relation and members
        mock_relation = Mock()
        mock_relation.id = 123
        mock_relation.tags = {
            'route': 'bus',
            'name': 'Bus Line 1',
            'operator': 'MVG'
        }
        
        mock_node = Mock()
        mock_node.lon = 11.55
        mock_node.lat = 48.15
        
        mock_member = Mock()
        mock_member.ref = 456
        mock_member.role = 'stop'
        mock_member.__class__ = overpy.RelationNode
        
        mock_relation.members = [mock_member]
        
        mock_result = Mock()
        mock_result.relations = [mock_relation]
        mock_result.get_node.return_value = mock_node
        mock_api.query.return_value = mock_result
        
        # Mock matplotlib to avoid actual plotting
        with patch('matplotlib.pyplot.show'):
            with patch('matplotlib.pyplot.subplots') as mock_subplots:
                mock_fig, mock_ax = Mock(), Mock()
                mock_subplots.return_value = (mock_fig, mock_ax)
                
                # Mock contextily
                with patch('contextily.add_basemap'):
                    # Mock file operations
                    with patch('geopandas.GeoDataFrame.to_file'):
                        p1.generate_pt_stops_and_route_file(
                            place="Munich, Germany",
                            manual_query=None,
                            output_file_stops="test_stops.gpkg",
                            custom_OSM_date="2023-01-01",
                        )
        
        # Check that overpass query was called
        mock_api.query.assert_called()
        assert '[date:"2023-01-01T00:00:00Z"]' in mock_api.query.call_args.args[0]
    
    @patch('osmnetfusion.p1_getFurtherOSMData.get_city_boundary')
    def test_generate_pt_stops_and_route_file_with_manual_query(self, mock_get_boundary):
        """Test PT stops generation with manual query file"""
        # Mock boundary
        mock_boundary = box(11.5, 48.1, 11.6, 48.2)
        mock_get_boundary.return_value = mock_boundary
        
        # Mock osmium handler
        with patch('osmium.SimpleHandler') as mock_handler_class:
            mock_handler = Mock()
            mock_handler_class.return_value = mock_handler
            
            # Mock matplotlib to avoid actual plotting
            with patch('matplotlib.pyplot.show'):
                with patch('matplotlib.pyplot.subplots') as mock_subplots:
                    mock_fig, mock_ax = Mock(), Mock()
                    mock_subplots.return_value = (mock_fig, mock_ax)
                    
                    # Mock contextily
                    with patch('contextily.add_basemap'):
                        # Mock file operations
                        with patch('geopandas.GeoDataFrame.to_file'):
                            p1.generate_pt_stops_and_route_file(
                                place="Munich, Germany",
                                manual_query="test_query.pbf",
                                output_file_stops="test_stops.gpkg"
                            )
            
class TestGenerateLanduseFile:
    """Test cases for generate_landuse_file function"""
    
    @patch('osmnetfusion.p1_getFurtherOSMData.ox.features_from_place')
    def test_generate_landuse_file_success(self, mock_features_from_place):
        """Test successful landuse file generation"""
        # Mock GeoDataFrame
        mock_gdf = gpd.GeoDataFrame({
            'geometry': [box(11.5, 48.1, 11.6, 48.2)],
            'landuse': ['residential'],
            'name': ['Residential Area']
        }, crs='EPSG:4326')
        mock_features_from_place.return_value = mock_gdf
        
        place = "Munich, Germany"
        tags = {"landuse": "residential"}
        cols = ["name", "landuse", "geometry"]
        output_file = "test_landuse.gpkg"
        
        # Mock file operations
        with patch('geopandas.GeoDataFrame.to_file'):
            p1.generate_landuse_file(place, output_file, tags, cols)
        
        # Check that features_from_place was called correctly
        mock_features_from_place.assert_called_once_with(place, tags)
    
    @patch('osmnetfusion.p1_getFurtherOSMData.ox.features_from_place')
    def test_generate_landuse_file_missing_columns(self, mock_features_from_place):
        """Test handling when requested columns don't exist"""
        # Mock GeoDataFrame with only some columns
        mock_gdf = gpd.GeoDataFrame({
            'geometry': [box(11.5, 48.1, 11.6, 48.2)],
            'landuse': ['residential']
        }, crs='EPSG:4326')
        mock_features_from_place.return_value = mock_gdf
        
        place = "Munich, Germany"
        tags = {"landuse": "residential"}
        cols = ["name", "landuse", "geometry", "nonexistent_column"]
        output_file = "test_landuse.gpkg"
        
        # Mock file operations
        with patch('geopandas.GeoDataFrame.to_file'):
            p1.generate_landuse_file(place, output_file, tags, cols)
        
        # Should only include existing columns
        assert mock_gdf.columns.tolist() == ['geometry', 'landuse']


class TestGenerateObjectsFile:
    """Test cases for generate_objects_file function"""
    
    @patch('osmnetfusion.p1_getFurtherOSMData.ox.features_from_place')
    def test_generate_objects_file_success(self, mock_features_from_place):
        """Test successful objects file generation"""
        # Mock GeoDataFrame
        mock_gdf = gpd.GeoDataFrame({
            'geometry': [Point(11.55, 48.15)],
            'amenity': ['bicycle_parking'],
            'name': ['Bike Parking 1']
        }, crs='EPSG:4326')
        mock_features_from_place.return_value = mock_gdf
        
        place = "Munich, Germany"
        output_file = "test_amenities.gpkg"
        tags = {"amenity": "bicycle_parking"}
        cols = ["name", "amenity", "geometry"]
        objects = "bike_amenities"
        
        # Mock file operations
        with patch('geopandas.GeoDataFrame.to_file'):
            p1.generate_objects_file(place, output_file, tags, cols, objects)
        
        # Check that features_from_place was called correctly
        mock_features_from_place.assert_called_once_with(place, tags)
    
    @patch('osmnetfusion.p1_getFurtherOSMData.ox.features_from_place')
    def test_generate_objects_file_no_cols_specified(self, mock_features_from_place):
        """Test objects file generation without specifying columns"""
        # Mock GeoDataFrame
        mock_gdf = gpd.GeoDataFrame({
            'geometry': [Point(11.55, 48.15)],
            'amenity': ['bicycle_parking'],
            'name': ['Bike Parking 1'],
            'capacity': ['10']
        }, crs='EPSG:4326')
        mock_features_from_place.return_value = mock_gdf
        
        place = "Munich, Germany"
        output_file = "test_amenities.gpkg"
        tags = {"amenity": "bicycle_parking"}
        
        # Mock file operations
        with patch('geopandas.GeoDataFrame.to_file'):
            p1.generate_objects_file(place, output_file, tags)
        
        # Should keep all columns when cols=None
        assert len(mock_gdf.columns) == 4


class TestMain:
    """Test cases for main function"""
    
    def test_main_all_features_enabled(self, tmp_path):
        """Test main function with all features enabled"""
        mock_config = _mock_config(tmp_path)
        
        # Mock all the functions
        with patch('osmnetfusion.p1_getFurtherOSMData.generate_pt_stops_and_route_file') as mock_pt:
            with patch('osmnetfusion.p1_getFurtherOSMData.generate_objects_file') as mock_objects:
                with patch('osmnetfusion.p1_getFurtherOSMData.generate_landuse_file') as mock_landuse:
                    with patch('os.makedirs'):
                        mock_pt.side_effect = lambda **kwargs: _write_output(kwargs["output_file_stops"])
                        mock_objects.side_effect = lambda *args, **kwargs: _write_output(args[1])
                        mock_landuse.side_effect = lambda *args, **kwargs: _write_output(args[1])
                        # Call main function
                        p1.main(mock_config)
                        
                        # Check that all functions were called
                        mock_pt.assert_called_once()
                        assert mock_objects.call_count == 2  # amenities and signals
                        assert mock_landuse.call_count == 3  # buildings, green_landuse, retail
    
    def test_main_selective_features(self, tmp_path):
        """Test main function with selective features enabled"""
        mock_config = _mock_config(tmp_path)
        
        # Mock all the functions
        with patch('osmnetfusion.p1_getFurtherOSMData.generate_pt_stops_and_route_file') as mock_pt:
            with patch('osmnetfusion.p1_getFurtherOSMData.generate_objects_file') as mock_objects:
                with patch('osmnetfusion.p1_getFurtherOSMData.generate_landuse_file') as mock_landuse:
                    with patch('os.makedirs'):
                        mock_pt.side_effect = lambda **kwargs: _write_output(kwargs["output_file_stops"])
                        mock_objects.side_effect = lambda *args, **kwargs: _write_output(args[1])
                        # Call main function with only PT stops and amenities
                        p1.main(mock_config, ptstops=True, amenities=True, 
                               buildings=False, landuse=False, retail=False, signals=False)
                        
                        # Check that only selected functions were called
                        mock_pt.assert_called_once()
                        mock_objects.assert_called_once()  # only amenities
                        mock_landuse.assert_not_called()

    def test_matching_manifest_does_not_skip_missing_dataset_file(self, tmp_path):
        config = _mock_config(tmp_path)
        with patch('osmnetfusion.p1_getFurtherOSMData.generate_objects_file') as mock_objects:
            with patch('osmnetfusion.p1_getFurtherOSMData.generate_landuse_file') as mock_landuse:
                mock_objects.side_effect = lambda *args, **kwargs: _write_output(args[1])
                mock_landuse.side_effect = lambda *args, **kwargs: _write_output(args[1])
                kwargs = {
                    "ptstops": False,
                    "amenities": True,
                    "buildings": True,
                    "landuse": False,
                    "retail": False,
                    "signals": False,
                }
                p1.main(config, **kwargs)

                manifest_path = Path(config.pt_stops_filepath).parent / "metadata.json"
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                assert "size_bytes" not in manifest["datasets"]["bike_amenities"]
                assert "created_at" not in manifest

                Path(config.bike_amenities_filepath).unlink()
                mock_objects.reset_mock()
                mock_landuse.reset_mock()
                p1.main(config, **kwargs)

        mock_objects.assert_called_once()
        mock_landuse.assert_not_called()

    def test_main_with_manual_osm_query(self, tmp_path):
        """Test main function with manual OSM query"""
        mock_config = _mock_config(tmp_path, manual=True)
        
        # Mock all the functions
        with patch('osmnetfusion.p1_getFurtherOSMData.generate_pt_stops_and_route_file') as mock_pt:
            with patch('osmnetfusion.p1_getFurtherOSMData.generate_objects_file'):
                with patch('osmnetfusion.p1_getFurtherOSMData.generate_landuse_file'):
                    with patch('os.makedirs'):
                        mock_pt.side_effect = lambda **kwargs: _write_output(kwargs["output_file_stops"])
                        # Call main function
                        p1.main(
                            mock_config,
                            ptstops=True,
                            amenities=False,
                            buildings=False,
                            landuse=False,
                            retail=False,
                            signals=False,
                        )
                        
                        # Check that PT function was called with manual query
                        mock_pt.assert_called_once()
                        assert mock_pt.call_args.kwargs["place"] == "Munich"
                        assert mock_pt.call_args.kwargs["manual_query"] == mock_config.manual_OSM_query_fp
                        assert Path(mock_pt.call_args.kwargs["output_file_stops"]).parent == Path(
                            mock_config.pt_stops_filepath
                        ).parent
                        assert mock_pt.call_args.kwargs["custom_OSM_date"] is None

class TestIntegration:
    """Integration tests for the module"""
    
    @patch('osmnetfusion.p1_getFurtherOSMData.ox.geocode_to_gdf')
    def test_full_workflow_city_boundary(self, mock_geocode_to_gdf):
        """Test the complete workflow for city boundary retrieval"""
        # Mock GeoDataFrame with boundary data
        mock_gdf = gpd.GeoDataFrame({
            'geometry': [box(11.5, 48.1, 11.6, 48.2)],
            'name': ['Munich']
        }, crs='EPSG:4326')
        mock_geocode_to_gdf.return_value = mock_gdf
        
        place = "Munich, Germany"
        boundary = p1.get_city_boundary(place)
        
        # Verify the results
        assert isinstance(boundary, Polygon)
        assert boundary.bounds == (11.5, 48.1, 11.6, 48.2)
    
    def test_settings_restoration(self, tmp_path):
        """Test that OSM settings are properly restored after main function"""
        original_settings = ox.settings.overpass_settings
        mock_config = _mock_config(tmp_path, custom_OSM_date="2023-01-01")
        observed_settings = []

        def write_landuse(*args, **kwargs):
            observed_settings.append(ox.settings.overpass_settings)
            _write_output(args[1])

        with patch('osmnetfusion.p1_getFurtherOSMData.generate_pt_stops_and_route_file') as mock_pt:
            with patch('osmnetfusion.p1_getFurtherOSMData.generate_objects_file') as mock_objects:
                with patch('osmnetfusion.p1_getFurtherOSMData.generate_landuse_file') as mock_landuse:
                    mock_pt.side_effect = lambda **kwargs: _write_output(kwargs["output_file_stops"])
                    mock_objects.side_effect = lambda *args, **kwargs: _write_output(args[1])
                    mock_landuse.side_effect = write_landuse
                    p1.main(mock_config)
        
        # Check that settings were restored
        assert ox.settings.overpass_settings == original_settings
        assert observed_settings
        assert all('[date:"2023-01-01T00:00:00Z"]' in setting for setting in observed_settings)


if __name__ == "__main__":
    pytest.main([__file__])
