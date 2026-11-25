# --------------------------------------------------
# Configuration
# --------------------------------------------------
COUNTERMEASURE = "base"
mean_CO_sizes_per_counter = {
    "base"  : 148_132,
    "dfs"   : 135_621,
    "rd"    : 220_120,
    "mrp"   : 195_599,
    "chf"   : 398_274,
}

std_CO_sizes_per_counter = {
    "base"  : 0,
    "dfs"   : 13_420,
    "rd"    : 5_061,
    "mrp"   : 4_434,
    "chf"   : 88_546,
}

win_size_per_counter = {
    "base"  : 10_000,
    "dfs"   : 10_000,
    "rd"    : 20_000,
    "mrp"   : 20_000,
    "chf"   : 30_000,
}

stride_per_counter = {
    "base"  : 50,
    "dfs"   : 50,
    "rd"    : 100,
    "mrp"   : 100,
    "chf"   : 100,
}

#window_size = win_size_per_counter[COUNTERMEASURE] #20_000
#stride = stride_per_counter[COUNTERMEASURE]#100

HDF5_FILE = f"/local/scratch/paraskevopoulosk/Datasets/{COUNTERMEASURE.upper()}/CHAM_IN/chameleon_{COUNTERMEASURE}_chunk_1_SAD.h5" #chameleon_{COUNTERMEASURE}_chunk_1_SAD.h5" #"/path/to/dataset.h5"chameleon_base_chunk_1_SAD.h5
OUTPUT_DIR = f"/local/scratch/paraskevopoulosk/Datasets/{COUNTERMEASURE.upper()}/SAD_OUT_test" #"./sad_results"

REFERENCE_TRACE = 0
REFERENCE_PINPOINT = 0

#TEMPLATE_LENGTH = 256
#win_size_per_counter[COUNTERMEASURE] #256
JITTER = 0 
#0.001*win_size_per_counter[COUNTERMEASURE]
#STRIDE = 10 
#stride_per_counter[COUNTERMEASURE]
TOP_K = 10

MIN_CO_LENGTH = 512
MAX_CO_LENGTH = None  # None = unrestricted

RANDOM_SEED = 42

def print_config(TEMPLATE_LENGTH, STRIDE):
    print("===========================")
    print("========== Config =========\n")
    print("-- Sliding Window Config")
    print(f"TEMPLATE SIZE: {TEMPLATE_LENGTH}")
    print(f"STRIDE {STRIDE}")
    print(f"SELECTION JITTER: {JITTER}")
    print(f"TOP_K: {TOP_K}")

    print("\n-- In/Out File Config")
    print(f"HDF5_FILE: {HDF5_FILE}")
    print(f"OUTPUT_DIR: {OUTPUT_DIR}")

    print("\n-- Template Trace Config")
    print(f"REFERENCE_TRACE: {REFERENCE_TRACE}")
    print(f"REFERENCE_PINPOINT: {REFERENCE_PINPOINT}")
    #print(f"TEMPLATE_LENGTH: {TEMPLATE_LENGTH}")
    #print(f"TOP_K: {TOP_K}")
    print("===========================")