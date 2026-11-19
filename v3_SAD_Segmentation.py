import os
import h5py
import numpy as np

# --------------------------------------------------
# Configuration
# --------------------------------------------------
COUNTERMEASURE = "base"


# output_file = f"{dataset_out_path}output_file.npy"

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

HDF5_FILE = f"/local/scratch/paraskevopoulosk/Datasets/{COUNTERMEASURE.upper()}/chameleon_{COUNTERMEASURE}_chunk_1_SAD.h5" #"/path/to/dataset.h5"chameleon_base_chunk_1_SAD.h5
OUTPUT_DIR = f"/local/scratch/paraskevopoulosk/Datasets/{COUNTERMEASURE.upper()}/SAD_OUT" #"./sad_results"

REFERENCE_TRACE = 0
REFERENCE_PINPOINT = 0

TEMPLATE_LENGTH = 512#win_size_per_counter[COUNTERMEASURE] #256
JITTER = 0 #0.001*win_size_per_counter[COUNTERMEASURE]
STRIDE = 10 #stride_per_counter[COUNTERMEASURE]
TOP_K = 10

MIN_CO_LENGTH = 512
MAX_CO_LENGTH = None  # None = unrestricted

RANDOM_SEED = 42

# --------------------------------------------------
# Dataset Loader
# --------------------------------------------------

def load_trace(h5, index):
    return h5[f"data/traces/trace_{index}"][:]


def load_pinpoint(h5, index, pinpoint_index):
    pinpoint = h5[f"metadata/pinpoints/pinpoints_{index}"][pinpoint_index]
    return int(pinpoint["start"]), int(pinpoint["end"])

# --------------------------------------------------
# Reference Selection
# --------------------------------------------------

def select_reference(h5):
    trace = load_trace(h5, REFERENCE_TRACE)

    start, end = load_pinpoint(
        h5, REFERENCE_TRACE, REFERENCE_PINPOINT
    )

    if JITTER != 0:
        rng = np.random.default_rng(RANDOM_SEED)
        start += rng.integers(-JITTER, JITTER + 1)
        end += rng.integers(-JITTER, JITTER + 1)
     

    start = max(0, start)
    end = min(len(trace), end)

    if end - start < 2 * TEMPLATE_LENGTH:
        raise ValueError("Selected CO is too short for both templates.")

    start_template = trace[start:start + TEMPLATE_LENGTH].copy()
    end_template = trace[end - TEMPLATE_LENGTH:end].copy()

    return start_template, end_template

# --------------------------------------------------
# SAD Calculation
# --------------------------------------------------

def calculate_sad(trace, template, stride):
    template_length = len(template)
    n_positions = (len(trace) - template_length) // stride + 1

    scores = np.empty(n_positions, dtype=np.int64)

    chunk_size = 100_000

    for chunk_start in range(0, n_positions, chunk_size):
        chunk_end = min(chunk_start + chunk_size, n_positions)

        positions = np.arange(chunk_start, chunk_end) * stride

        windows = np.lib.stride_tricks.sliding_window_view(
            trace, template_length
        )[positions]

        differences = np.abs(
            windows.astype(np.int32) -
            template.astype(np.int32)
        )

        scores[chunk_start:chunk_end] = np.sum(
            differences, axis=1, dtype=np.int64
        )

    return scores

# --------------------------------------------------
# Candidate Selection
# --------------------------------------------------

def find_candidates(scores, stride, top_k):
    indices = np.argpartition(scores, min(top_k, len(scores)) - 1)[
        :min(top_k, len(scores))
    ]

    indices = indices[np.argsort(scores[indices])]

    return [
        (int(index * stride), int(scores[index]))
        for index in indices
    ]

# --------------------------------------------------
# Joint Boundary Selection
# --------------------------------------------------

def select_boundaries(start_scores, end_scores, trace_length):
    start_candidates = find_candidates(
        start_scores, STRIDE, TOP_K
    )

    end_candidates = find_candidates(
        end_scores, STRIDE, TOP_K
    )

    start_median = max(float(np.median(start_scores)), 1.0)
    end_median = max(float(np.median(end_scores)), 1.0)

    best_pair = None
    best_score = float("inf")

    for start, start_sad in start_candidates:
        for end_template_start, end_sad in end_candidates:

            end = end_template_start + TEMPLATE_LENGTH

            duration = end - start

            if duration < MIN_CO_LENGTH:
                continue

            if MAX_CO_LENGTH is not None and duration > MAX_CO_LENGTH:
                continue

            if end > trace_length:
                continue

            score = (
                start_sad / start_median +
                end_sad / end_median
            )

            if score < best_score:
                best_score = score
                best_pair = (start, end)

    return best_pair


def print_config():
    print("===========================")
    print("========== Config =========\n")
    print("-- Sliding Window Config")
    print(f"TEMPLATE SIZE: {TEMPLATE_LENGTH}")
    print(f"STRIDE {STRIDE}")
    print(f"SELECTION JITTER: {JITTER}")

    print("\n-- In/Out File Config")
    print(f"HDF5_FILE: {HDF5_FILE}")
    print(f"OUTPUT_DIR: {OUTPUT_DIR}")

    print("\n-- Template Trace Config")
    print(f"REFERENCE_TRACE: {REFERENCE_TRACE}")
    print(f"REFERENCE_PINPOINT: {REFERENCE_PINPOINT}")
    print(f"TEMPLATE_LENGTH: {TEMPLATE_LENGTH}")
    #print(f"TOP_K: {TOP_K}")
    print("===========================")




# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print_config()
    with h5py.File(HDF5_FILE, "r") as h5:

        n_traces = len(h5["data/traces"])

        start_template, end_template = select_reference(h5)

        for index in range(n_traces):

            trace = load_trace(h5, index)

            start_scores = calculate_sad(
                trace, start_template, STRIDE
            )

            end_scores = calculate_sad(
                trace, end_template, STRIDE
            )

            boundaries = select_boundaries(
                start_scores, end_scores, len(trace)
            )

            output_file = os.path.join(
                OUTPUT_DIR, f"trace_{index}.txt"
            )

            with open(output_file, "w") as f:
                if boundaries is None:
                    f.write("nan\tnan\n")
                else:
                    f.write(f"{boundaries[0]}\t{boundaries[1]}\n")

            print(f"Processed trace {index}/{n_traces - 1}")


if __name__ == "__main__":
    main()
