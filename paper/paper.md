---
title: 'OSMNetFusion: Topological Simplification for Multimodal Transport Networks with Attribute-Preservation and Enrichment'
tags:
  - Python
  - network simplification
  - network topology
  - OpenStreetMap
  - spatial analyses
  - graph simplification
  - attribute merging
authors:
  - name: Victoria Dahmen
    orcid: 0009-0004-0392-2526
    corresponding: true # (This is how to denote the corresponding author)
    # equal-contrib: true
    affiliation: "1,2" # (Multiple affiliations must be quoted)
  - name: Klaus Bogenberger
    orcid: 0000-0003-3868-9571
    corresponding: false # (This is how to denote the corresponding author)
    # equal-contrib: true
    affiliation: 1 # (Multiple affiliations must be quoted)
#   - name: ...
#     orcid: ...
#     equal-contrib: true # (This is how you can denote equal contributions between multiple authors)
#     affiliation: 1
affiliations:
 - name: Chair of Traffic Engineering and Control, Technical University of Munich, Germany
   index: 1
 - name: Institute of Cartography and Geoinformation, ETH Zurich, Switzerland
   index: 2
date: 16 June 2026
bibliography: paper.bib

---

# Summary

The [`OSMNetFusion`](https://github.com/VictoriaDhmn/OSMNetFusion) package is a tool designed to simplify and enrich OpenStreetMap (OSM) networks to facilitate their use for further mobility or geospatial analyses. It provides researchers, transport analysts and urban planners with a simplified, information-rich, multimodal transport network that retains essential information for various transport applications. With only the location of interest as required input, this tool reduces network complexity, both in terms of topology and street morphology, by merging nodes (intersections) and edges (road segments), including parallel links. It preserves and restructures selected tag information, while also integrating additional open-source data such as elevation and public transport stops. The resulting network supports the easy selection of transport-mode-specific subnetworks (e.g., walking, cycling, motorised), making them easier to analyse and visualise.

# Statement of need

`OSMNetFusion` offers an approach to creating a streamlined yet information-rich network, which is multimodal, versatile, and well-suited for spatial network analyses, transportation planning, and mobility services. Raw OSM networks are highly detailed (e.g., dual carriageways, separately mapped cycle paths and sidewalks, complex intersections), while the information relevant to each mode of transport is spread across many, often inconsistently used tags [@Viero:2025].
By merging different types of OSM data with external geographic data and then simplifying the network topology and street morphology with reduced loss of attribute-information, this framework enables efficient, transport-mode-specific analyses for researchers, transport analysts and urban planners. For instance, `OSMNetFusion`'s network simplification and high information density have already been used for bicycle routing, where route choice is affected by many variables [@Dahmen:2025]. Similarly, perceived stress levels of cyclists have also been studied [@Takayasu:2024]. Furthermore, it could aid mobility service providers to strategically place stations by mapping accessibility based on factors like bike racks and elevation.

# State of the field

Multimodal urban mobility can be represented as a multilayer transport network, with one layer per mode of transport [@Alessandretti_2022]. Several existing open-source tools address network simplification for various use-cases in geospatial and mobility analysis. 

Tools such as [`OSMnx`](https://github.com/gboeing/osmnx) [@Boeing:2024] also offer simplification capabilities by removing interstitial nodes and consolidating nearby intersections [@Boeing:2025Simplification]. The attributes of merged edges are retained, and since version 2.0, users can define how these are aggregated (e.g., summing lengths) and which nodes should not be removed (e.g., traffic signals). However, the resulting attributes remain (lists of) raw OSM tags that are not structured by mode of transport, and parallel links, such as separately mapped cycle paths or sidewalks, are not merged. `OSMNetFusion` builds on `OSMnx` for the network retrieval and initial simplification; it performs additional simplification (including merging of parallel links) and restructures and aggregates the tag information into mode-specific attributes.

Fleischmann and Vybornova focus on the detection of artifacts in street networks [@Fleischmann:2024] and published [`neatnet`](https://github.com/uscuni/neatnet) [@Fleischmann:2025], which simplifies street geometry towards a morphological representation of street space. While both tools simplify the street morphology, `neatnet` focuses on analyses of urban form, whereas `OSMNetFusion` is designed for mode-specific transport analyses and hence retains a transport network with mode-specific attributes. The two tools therefore complement each other: `neatnet` is well-suited for studies in which the street morphology itself is of interest, and `OSMNetFusion` for studies that require mode-specific network information.

Further, Ballo et al. developed a road space reallocation tool [@Ballo:2024b], [`SNMan`](https://github.com/lukasballo/snman), which includes a topological network simplification with a reconstruction and visualisation of the lanes per link [@Ballo:2024a]. In summary, `OSMNetFusion` specifically aims to simplify multimodal networks (pedestrian, cyclist, motorised traffic) while retaining mode-specific information and integrating additional open-source data, a combination needed for comprehensive, mode-specific mobility analyses.

# Software Design 

The framework is composed of three key steps: data retrieval, network enrichment, and network simplification, as visualised in Figure \autoref{fig:softwareDesign}.

![Software design of OSMNetFusion. \label{fig:softwareDesign}](../visualisations/Software_design.png){width=95%}

The config file contains key parameters that can be set as desired, and a wide range of additional parameters that can be altered, e.g., to change the degree of simplification. This package leverages parallel programming to reduce runtime (if supported by the local machine). 

## Data retrieval

OSM networks contain a wide range of metadata tags covering information from road surface to speed limits and lighting conditions. The OSM platform also contains many items other than the road network, such as information about land-use, public transit, restaurants and mobility-related infrastructure. Additionally, there also exists other relevant open-source data. Hence, data is gathered from all three categories. 

## Network enrichment

All the downloaded data is added to the OSM network to create an enriched, detailed network that captures more than just the road layout. This multi-layered network provides the foundation for the last step, where the network is topologically simplified (consolidated) to produce a model that supports various modes of transport and retains essential topographic and infrastructure characteristics. 

## Network simplification

The topological simplification (and subsequent merging) consists of 8 key steps. The process is visualised in Fig. \autoref{fig:simplSteps}. An example of the topological simplification is shown in Fig. \autoref{fig:example1} and \autoref{fig:example2}.

![Simplification steps.\label{fig:simplSteps}](../visualisations/Vis_SimplificationSteps.png){width=80%}

![Before vs. after the simplification.\label{fig:example1}](../visualisations/Vis_Example_network_simplified.png){width=60%}

![Mode-specific simplified network: motorized traffic.\label{fig:example2}](../visualisations/Vis_Example_network_motorized.png){width=60%}

## Information Preservation and Tag Restructuring

It is no trivial task to merge nodes or edges which have a wide range of information associated to them. Hence, the structure visualised in Figure \autoref{fig:attrStructure} was conceptualised. For each consolidated edge, there are sets of attributes that are each associated with a specific mode (bike, walk, PT, car) and a set of general/high-level attributes (like the object ID). Additionally, four tags denote the accessibility of an edge to the key modes of transport, ensuring the easy selection of mode-specific subnetworks. For a given link, each edge is directional, so if the link is bidirectional (i.e., not one-way for all modes that may access the link), \textit{Edge UV} and \textit{Edge VU} are separate entities. Each edge object retains metadata relevant to its allowed modes of travel. The object-oriented approach reflects this design. Each link object has one or two edges, which in turn may have walking, cycling, and motorized path objects.

![Structure of the information of the link (black arrow) and edge objects (orange arrows).\label{fig:attrStructure}](../visualisations/Vis_AttrStructure.png){width=35%}

The consolidation process of the node/edge attributes (including the geometries) is explained in depth in the documentation. The result is a compact, well-organised network that is both efficient for computational tasks, accurate and information-rich for practical applications.

# Research impact statement

This tool has enabled various research contributions. [@Takayasu:2024] used the enriched network of Munich to derive infrastructure-quality along routes. [@Dahmen:2025] built a multi-criteria bicycle routing algorithm on the simplified network, using a wide range of attributes. Bicycle routes generated on this network were used to incorporate bicycle-route quality into mode choice models and to derive additional variables like land-use and PT accessibility/density [@dahmen_modechoice_2024; @Dahmen_IMR], and to study sequence effects along cyclists' routes [@dahmen_2026_sequence]. In these applications, the simplification reduced the Munich network (16 km2) from 35,434 to 12,401 edges (decrease of 65 %; 69% reduction for nodes); and it was also applied to Montreal and Zurich. These examples document use within the authors' research rather than independent adoption. Separately, an independent review of street-network simplification methods discusses `OSMNetFusion` among related toolboxes [@Fleischmann:2025].

# AI Usage Disclosure

Generative AI (GitHub Copilot, powered by Claude) was used to assist in creating a first draft of the the software design figure, which was then reviewed and edited by the authors, and in generating the installation instructions. All software design decisions, algorithmic implementations were curated by the authors themselves. 

# Acknowledgements

Victoria Dahmen acknowledges funding by the TUM Georg Nemetschek Institute Artificial Intelligence for the Built World, and support from Margarita Piscenco on refactoring parts of the code. 
The author confirms that there are no potential conflicts of interest related to this research. 

# References