#!/usr/bin/env bash
set -e
gmshToFoam cht_regions.msh
splitMeshRegions -cellZones -overwrite
foamMultiRun > log.foamMultiRun 2>&1
