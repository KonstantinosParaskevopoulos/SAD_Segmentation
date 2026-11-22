SAD reference implementation
=============================

## Install:
    pip install numpy h5py

## Run:
    python sad_segmentation.py

Edit the configuration block at the top of sad_segmentation.py.

## Expected HDF5 layout: 
    data/traces/trace_0
    data/traces/trace_1
    ...
    metadata/pinpoints/pinpoints_0
    metadata/pinpoints/pinpoints_1
    ...
    

- Pinpoints may be structured records with "start"/"end" fields or Nx2 arrays.
The end coordinate is exclusive.

- The script loads one trace at a time. It extracts a short template from the
jittered CO selection in the reference trace, locates that template in each
trace using SAD, and reconstructs the full CO interval.

- Assumption: the CO duration is constant across traces.

- Each accepted trace gets one output file containing one start<TAB>end line.
COARSE_STRIDE=1 performs an exhaustive search; larger values use a coarse
search followed by local sample-by-sample refinement.

## Config Notes
- --tl 5000 
- --s as-is (1)

========== Config =========

#### Sliding Window Config
- TEMPLATE SIZE: 5000
- STRIDE 1
- SELECTION JITTER: 0
- TOP_K: 10

#### In/Out File Config
- HDF5_FILE: /local/scratch/paraskevopoulosk/Datasets/BASE/chameleon_base_chunk_1_SAD.h5
- OUTPUT_DIR: /local/scratch/paraskevopoulosk/Datasets/BASE/SAD_OUT

#### Template Trace Config
- REFERENCE_TRACE: 0
- REFERENCE_PINPOINT: 0