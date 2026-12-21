# OSMNetFusion

## Overview

**OSMNetFusion**: A **topologically-simplified** OSM network, where **tag-information** is preserved, enriched with additional (open!) data sources - designed to provide a streamlined, **multimodal** transport network. **The only input required is the location of interest.** 

Raw OpenStreetMap networks can be difficult to use directly for multimodal transport network analysis. Intersections and parallel paths for different transport modes create a complex topology, while simplifying the network can lose useful OSM attributes. OSMNetFusion addresses this by simplifying the topology while combining and preserving link information, facilitating transport analyses.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17485918.svg)](https://doi.org/10.5281/zenodo.17485918)

- Idea
- Input data
- How to
- Methodology
- Tags / Attributes
- Misc: Contact, Credits, Licence, Todos

This is an example of the intial network (dark blue) and the resulting network (light blue) with the merged tags of a selected link with general ('g'), bicycle ('b'), walking ('w') and motorized traffic ('m') attributes:

<table>
  <tr>
    <td><img src="visualisations/Vis_OSMNetFusion_2.png" alt="Simplified topology (light blue)" style="width: 300px;"/></td>
    <td><img src="visualisations/Vis_OSMNetFusion_Attributes.png" alt="Attribute per directed edge" style="width: 300px;"/></td>
  </tr>
</table>

---

## Idea

### Enrichment

1. The road network is downloaded from OpenStreetMap using osmnx, including all kinds of paths and roads. Each edge has associated 'tags'.
   - Example: Edge `154470138` (a section of Adalbertstraße, Munich) has tags `['bicycle_road':'yes','cycleway':'opposite','max_speed':30]`. [See here](https://www.openstreetmap.org/way/154470138#map=18/48.15262/11.57712).
2. There are two categories of additional information that is not readily available via OSM tags:
   - Derived from OSM data, e.g., bicycle amenities, green land-use, building coverage.
   - Other open-source data, e.g., elevation data.
3. Upon gathering the data, it is integrated into the network by assigning it to the individual edges/nodes.

### Simplified topology

- The OSM network includes comprehensive but complex topological information. This is both due to the multitude of complex intersections and the different paths for the various modes of transport. Here the topology is simplified to obtain a clearer street layout.
- Tags of the individual directed links are carefully merged to minimize information loss. Considered tags are listed below.

### Multimodal

- Initially, the simplification disregards accessibility by different transport modes, but this is accounted for when merging information.
- Each link is labelled based on its accessibility by foot, bike, motorized traffic (and public transport - in progress). This allows easy extraction of networks by mode of transport.

**Note**: This approach is tailored to OSM data. The simplification should theoretically work for custom networks, but this has not been tested.   
**Note**: The **degree of simplification** can be customized in `configFile`.  
**Note**: Trajectory data can easily be map-matched to a mode-specific network using tools like [LeuvenMapMatching](https://github.com/wannesm/LeuvenMapMatching).  
**Note**: The network can easily be mapped back to the initial OSM network using `l_osmid`.  

## Input data

- **Location of Interest**: Specify using coordinates or the city's OSM name.
- **Optional - Cycle path widths**: Cycle path widths based on an `.shp` file as a `.csv` file (`osmid, width_cycle_path`).

## Installation

Python 3.12 is the supported target. Runtime dependencies are declared in `pyproject.toml` and installed automatically (Contextily, Fiona, GeoPandas, Matplotlib, NumPy, Osmium, OSMnx, Overpy, pandas, psutil, PyProj, Requests, scikit-learn, SciPy, and Shapely). Pytest is included in the Conda environment for running the tests.

To create the Conda environment, run these commands from the repository root:

```bash
conda env create -f environment.yml
conda activate osmnetfusion
```

Alternatively, install in a virtual environment:

```bash
git clone https://github.com/VictoriaDhmn/OSMNetFusion.git
cd OSMNetFusion
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

On Windows PowerShell, create and activate the environment with:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

Then run the two `python -m pip` commands above. To use `Example_code.ipynb`, install the optional notebook dependencies into the same environment:

```bash
python -m pip install -e ".[notebook]"
```

## Usage

Set the location and version in `src/osmnetfusion/configFile.py` (or use the defaults). From the repository root, run the full pipeline as a package:

```bash
python3.12 -m osmnetfusion.runSimplification
```

In Python or a notebook, use the package function:

```python
from osmnetfusion.runSimplification import runSimplification

runSimplification()
```

See `Example_code.ipynb` for a notebook example. To run the script manually instead, run it from `src/osmnetfusion` and set `network_data_dir = '../../network_data/'` and `regional_data_dir = '../../regional_data/'` in `configFile.py`.

By default, network inputs and outputs are saved under `network_data/<version>/`. The final simplified network is `p3_<version>_simplified.gpkg`; the default version is `Munich_TEST`. Additional regional input data is stored under `regional_data/`.

Regional OSM data is cached per dataset in each city's `regional_data/<city>/osmnx/` folder. Mismatching metadata or missing output triggers a fresh query for that dataset. To refresh current data, remove that city's `metadata.json` and rerun the desired regional-data steps. Elevation data is cached in `network_data/<version>/add_data/metadata.json`. On first use, an existing elevation file is adopted only if its node IDs match the current network; matching data is then reused on later runs. Failed API batches are stored as missing values and marked partial so a later run retries only those nodes.

Set `custom_OSM_date` in `configFile.py` to a date or ISO 8601 datetime to request a historical snapshot for API-backed OSM queries. Changing the date triggers fresh queries for cached datasets. 

**External API limitations:** The public Overpass API has been frequently overloaded recently, so queries may need to be retried at different times. Open Elevation currently limits requests to 1,000 coordinates per day, which can leave gradient information incomplete. Missing elevations are cached and retried on a later run; an alternative elevation provider is being investigated.

Runtime: approx. 10-20mins for a 9km2 area, if all steps are executed. As the steps build on each other, `p3_simplification` may be executed standalone, yet if `p1_getFurtherOSMData` is altered, the subsequent steps must be rerun.

---

## Methodology

1. `p1_getOSMNetwork`: Download OSM network and a selection of available tags.
2. `p1_getFurtherOSMData`: Download specific OSM data such as bicycle amenities for the region of interest.
3. `p1_getOtherData`: Download other additional open-source information.
4. `p2_enrichData`: Add the collected information to each edge in the OSM network, e.g., bicycle amenities within 400m, predominant land-use within a 200m radius. **AND** perform processing to adapt/improve the network, e.g., merge duplicate columns, add cycleway category.
5. `p3_simplification`: Process the network to obtain a simplified version where there is one edge per 'road' with attributes of related paths and roads.
   - Example:
     ```
     |F|R|R|B|F|  where R: road
     |F|R|R|B|F|        F: foot path  --> |  i.e. consolidate all information into one edge
     |F|R|R|B|F|        B: bike path
     ```
6. `p3_functions`: Functions for `p3_simplification`. 

More details on the methodology can be found [here](https://syncandshare.lrz.de/getlink/fiBGRRrPDCYzWHYNzjnXWq/OSMNetFusion_2024_08_30.pdf). 

## Tags / Attributes

### Implemented Tags/Attributes

#### General Mode Information

| Tag/Attribute           | Description                               | Source                    |
|-------------------------|-------------------------------------------|---------------------------|
| `access_bike`           | self.access_bike                          | -                         |
| `access_walk`           | self.access_walk                          | -                         |
| `access_motorized`      | self.access_motorized                     | -                         |
| `access_PT`             | self.access_PT                            | -                         |

#### General Single Values

| Tag/Attribute           | Description                               | Source                    |
|-------------------------|-------------------------------------------|---------------------------|
| `g_u`                   | self.u                                    | (OSM)                     |
| `g_v`                   | self.v                                    | (OSM)                     |
| `g_id`                  | self.id                                   | -                         |
| `g_lit`                 | self.lit                                  | OSM tag                   |
| `g_incline`             | self.incline                              | Open-source tool          |
| `g_gradient`            | self.gradient                             | (Open-source tool)        |
| `g_height_difference`   | self.height_difference                    | (Open-source tool)        |
| `g_severity`            | self.severity                             | (Open-source tool)        |
| `g_reversed`            | self.reversed                             | -                         |
| `g_crossing`            | self.crossing                             | OSM tag                   |
| `g_green_ratio`         | self.green_ratio                          | OSM other                 |
| `g_retail_ratio`        | self.retail_ratio                         | OSM other                 |
| `g_building_ratio`      | self.building_ratio                       | OSM other (not so useful) |
| `g_geometry`            | self.geometry                             | (OSM tag)                 |
| `g_geo_linear`          | self.geom_linear                          | -                         |
| `g_geo_reassigned`      | self.geom_reassigned                      | -                         |
| `g_parkingL`            | self.parking_left                         | OSM tag                   |
| `g_parkingR`            | self.parking_right                        | OSM tag                   |

#### Multiple Values

| Tag/Attribute           | Description                               | Source                    |
|-------------------------|-------------------------------------------|---------------------------|
| `l_id`                  | self.l_id                                 | (OSM)                     |
| `l_osmid`               | self.l_osmid                              | (OSM tag)                 |
| `l_old_u`               | self.l_old_u                              | (OSM tag)                 |
| `l_old_v`               | self.l_old_v                              | (OSM tag)                 |
| `l_highway`             | self.l_highway                            | OSM tag                   |
| `l_hw_rank`             | self.l_highway_rank                       | (OSM tag)                 |

#### Walking Attributes

| Tag/Attribute           | Description                               | Source                    |
|-------------------------|-------------------------------------------|---------------------------|
| `w_length`              | self.walkEdge.length                      | -                         |
| `w_surface`             | self.walkEdge.surface                     | OSM tag                   |
| `w_smoothness`          | self.walkEdge.smoothness                  | OSM tag                   |
| `w_width`               | self.walkEdge.width                       | OSM tag                   |
| `w_segregated`          | self.walkEdge.segregated                  | OSM tag                   |

#### Bike Attributes

| Tag/Attribute           | Description                               | Source                    |
|-------------------------|-------------------------------------------|---------------------------|
| `b_length`              | self.bicycleEdge.length                   | -                         |
| `b_surface`             | self.bicycleEdge.surface                  | OSM tag                   |
| `b_smoothness`          | self.bicycleEdge.smoothness               | OSM tag                   |
| `b_width`               | self.bicycleEdge.width                    | OSM tag (or manual input) |
| `b_bike_road`           | self.bicycleEdge.bicycle_road             | OSM tag                   |
| `b_oneway`              | self.bicycleEdge.oneway                   | OSM tag                   |
| `b_category`            | self.bicycleEdge.cycleway_category        | OSM tag                   |
| `b_attributes`          | self.bicycleEdge.cycleway_attributes      | OSM tag                   |
| `b_segregated`          | self.bicycleEdge.segregated               | OSM tag                   |
| `b_amntyOn`             | self.bicycleEdge.amenity_on               | OSM other                 |
| `b_amntyNearby`         | self.bicycleEdge.amenity_nearby           | OSM other                 |
| `b_bikeracks`           | self.bicycleEdge.bike_parking_on          | OSM other                 |

#### Motorized Attributes

| Tag/Attribute           | Description                               | Source                    |
|-------------------------|-------------------------------------------|---------------------------|
| `m_length`              | self.motorizedEdge.length                 | -                         |
| `m_width`               | self.motorizedEdge.width                  | OSM tag                   |
| `m_lanes`               | self.motorizedEdge.lanes                  | OSM tag                   |
| `m_oneway`              | self.motorizedEdge.oneway                 | OSM tag                   |
| `m_maxspeed`            | self.motorizedEdge.maxspeed               | OSM tag                   |
| `m_pt_stop`             | self.motorizedEdge.pt_stop                | OSM other                 |
| `m_pt_routes`           | self.motorizedEdge.pt_routes              | OSM other                 |

### To Add New Tags/Attributes

To add new tags or attributes, follow these steps:

1. **Update Based on Tag Source:**
   - **For OSM Tags (based on OSM edge ID):**
     - Add the tag to the `tags` dictionary in `p1_getOSMNetwork`.
   - **For Other OSM Data (e.g., land-use, based on coordinates or nearby occurrences):**
     - Add the tag to `p1_getFutherOSMData`.
     - Include it in the enrichment process in `p2_enrichData`.
   - **For Other Open-Source Data (based on coordinates or nearby occurrences):**
     - Add the tag to `p1_getOtherData`.
     - Include it in the enrichment process in `p2_enrichData`.
2. **Update Edge/Node Class:**
   - Add the new attribute to the `__init__()` method and `to_dict()` method of the `p3_functions.AnEdge` (or `Node`) class.

---

## Contact

For any questions regarding OSMNetFusion, please reach out to Victoria Dahmen via ldahmen [at] ethz.ch, or [submit an issue](https://github.com/VictoriaDhmn/OSMNetFusion/issues) on GitHub.


## License

MIT License.

