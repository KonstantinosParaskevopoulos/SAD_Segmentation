import os
import h5py
import numpy as np
import config
import argparse

# 1 Template based on the whole Reference CO execution
# 1 SAD Sliding Window Pass:
#   - The length of the template will also be the length of the COs the tool finds
# TODO Hasn't been Implemented yet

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

def select_reference(h5, template_length):
    trace = load_trace(h5, config.REFERENCE_TRACE)

    start, end = load_pinpoint(
        h5, config.REFERENCE_TRACE, config.REFERENCE_PINPOINT
    )

    if config.JITTER != 0:
        rng = np.random.default_rng(config.RANDOM_SEED)
        start += rng.integers(-config.JITTER, config.JITTER + 1)
        end += rng.integers(-config.JITTER, config.JITTER + 1)
     

    start = max(0, start)
    end = min(len(trace), end)

    if end - start < 2 * template_length: #config.TEMPLATE_LENGTH:
        raise ValueError("Selected CO is too short for both templates.")

    start_template = trace[start:start + template_length].copy()  #config.TEMPLATE_LENGTH
    end_template = trace[end - template_length:end].copy() #config.TEMPLATE_LENGTH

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

def select_boundaries(start_scores, end_scores, trace_length, template_length, stride):
    start_candidates = find_candidates(
        start_scores, stride, config.TOP_K #config.stride
    )

    end_candidates = find_candidates(
        end_scores, stride, config.TOP_K #config.stride
    )

    start_median = max(float(np.median(start_scores)), 1.0)
    end_median = max(float(np.median(end_scores)), 1.0)

    best_pair = None
    best_score = float("inf")

    for start, start_sad in start_candidates:
        for end_template_start, end_sad in end_candidates:

            end = end_template_start + template_length #config.TEMPLATE_LENGTH

            duration = end - start

            if duration < config.MIN_CO_LENGTH:
                continue

            if config.MAX_CO_LENGTH is not None and duration > config.MAX_CO_LENGTH:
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

# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Create a smaller Chameleon HDF5 test dataset."
    )

    parser.add_argument(
        "-tl", "--template_length",
        type=int,
        required=True,
        help="Template Length in Samples."
    )

    parser.add_argument(
        "-s", "--stride",
        type=int,
        required=True,
        help="Template Sliding Window in Samples."
    )

    args = parser.parse_args()
    TEMPLATE_LENGTH=args.template_length
    STRIDE=args.stride

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    
    config.print_config(TEMPLATE_LENGTH, STRIDE)
    
    with h5py.File(config.HDF5_FILE, "r") as h5:

        n_traces = len(h5["data/traces"])

        start_template, end_template = select_reference(h5, TEMPLATE_LENGTH)

        for index in range(n_traces):

            trace = load_trace(h5, index)

            start_scores = calculate_sad(
                trace, start_template, STRIDE #config.STRIDE
            )

            end_scores = calculate_sad(
                trace, end_template, STRIDE #config.STRIDE
            )

            boundaries = select_boundaries(
                start_scores, end_scores, len(trace), TEMPLATE_LENGTH, STRIDE
            )

            output_file = os.path.join(
                config.OUTPUT_DIR, f"trace_{index}.txt"
            )

            with open(output_file, "w") as f:
                if boundaries is None:
                    f.write("nan\tnan\n")
                else:
                    f.write(f"{boundaries[0]}\t{boundaries[1]}\n")

            print(f"Processed trace {index}/{n_traces - 1}")


if __name__ == "__main__":
    main()
