import os
import h5py
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


# -------------------- Configuration --------------------

HDF5_FILE = "/path/to/dataset.h5"
OUTPUT_DIR = "./sad_results"

TRACES_GROUP = "data/traces"
PINPOINTS_GROUP = "metadata/pinpoints"

REFERENCE_TRACE = 0
REFERENCE_PINPOINT = 0

TEMPLATE_LENGTH = 256
TEMPLATE_OFFSET = None  # None: take the template from the middle of the CO

JITTER = 20              # Maximum absolute jitter per boundary, in samples
RANDOM_SEED = 1234

COARSE_STRIDE = 10       # Set to 1 for an exhaustive search
BATCH_SIZE = 256
MAX_SAD = None           # None: always accept the best match


# -------------------- Dataset loading --------------------

def load_trace(h5_file, index):
    """Load only the requested trace."""
    return np.asarray(h5_file[f"{TRACES_GROUP}/trace_{index}"])


def load_pinpoint(h5_file, trace_index, pinpoint_index=0):
    points = h5_file[f"{PINPOINTS_GROUP}/pinpoints_{trace_index}"]
    point = points[pinpoint_index]

    if points.dtype.names:
        return int(point["start"]), int(point["end"])

    return int(point[0]), int(point[1])


def get_trace_indices(h5_file):
    names = h5_file[TRACES_GROUP].keys()
    return sorted(
        int(name.split("_")[-1])
        for name in names if name.startswith("trace_")
    )


# -------------------- Reference selection --------------------

def select_reference(h5_file, rng):
    trace = load_trace(h5_file, REFERENCE_TRACE)
    true_start, true_end = load_pinpoint(
        h5_file, REFERENCE_TRACE, REFERENCE_PINPOINT
    )

    start = max(0, true_start + int(rng.integers(-JITTER, JITTER + 1)))
    end = min(len(trace), true_end + int(rng.integers(-JITTER, JITTER + 1)))

    if start >= end:
        raise ValueError("Jitter produced invalid reference boundaries.")

    co_length = end - start

    if TEMPLATE_LENGTH > co_length:
        raise ValueError("TEMPLATE_LENGTH is larger than the selected CO.")

    offset = ((co_length - TEMPLATE_LENGTH) // 2
              if TEMPLATE_OFFSET is None else TEMPLATE_OFFSET)

    if offset < 0 or offset + TEMPLATE_LENGTH > co_length:
        raise ValueError("Template falls outside the selected CO.")

    template = trace[start + offset:start + offset + TEMPLATE_LENGTH].copy()

    print(f"Selected reference CO: [{start}, {end})")
    print(f"Template: [{start + offset}, {start + offset + TEMPLATE_LENGTH})")

    return template, co_length, offset


# -------------------- SAD matching --------------------

def find_best_match(trace, template, search_start, search_end):
    """Find the lowest-SAD template position in [search_start, search_end)."""
    windows = sliding_window_view(trace, len(template))
    template = template.astype(np.int32, copy=False)

    best_position = None
    best_score = None

    def check_positions(positions):
        nonlocal best_position, best_score

        for i in range(0, len(positions), BATCH_SIZE):
            batch_positions = positions[i:i + BATCH_SIZE]
            batch = windows[batch_positions].astype(np.int32, copy=False)
            scores = np.abs(batch - template).sum(axis=1, dtype=np.int64)

            j = int(np.argmin(scores))
            score = int(scores[j])

            if best_score is None or score < best_score:
                best_score = score
                best_position = int(batch_positions[j])

    # Coarse pass.
    check_positions(np.arange(search_start, search_end, COARSE_STRIDE))

    # Sample-by-sample refinement around the best coarse match.
    left = max(search_start, best_position - COARSE_STRIDE)
    right = min(search_end, best_position + COARSE_STRIDE + 1)
    check_positions(np.arange(left, right))

    return best_position, best_score


def segment_trace(trace, template, co_length, template_offset):
    # Restrict matches so the reconstructed CO fits inside the trace.
    search_start = template_offset
    search_end = len(trace) - co_length + template_offset + 1

    if search_end <= search_start:
        raise ValueError("Reference CO is longer than the current trace.")

    match_position, score = find_best_match(
        trace, template, search_start, search_end
    )

    if MAX_SAD is not None and score > MAX_SAD:
        return None, None, score

    start = match_position - template_offset
    return start, start + co_length, score


# -------------------- Main --------------------

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    rng = np.random.default_rng(RANDOM_SEED)

    with h5py.File(HDF5_FILE, "r") as h5_file:
        trace_indices = get_trace_indices(h5_file)
        template, co_length, template_offset = select_reference(h5_file, rng)

        start_errors = []
        end_errors = []

        for index in trace_indices:
            trace = load_trace(h5_file, index)

            start, end, score = segment_trace(
                trace, template, co_length, template_offset
            )

            if start is None:
                print(f"Trace {index}: rejected (SAD={score})")
                continue

            output_path = os.path.join(OUTPUT_DIR, f"trace_{index}.txt")
            with open(output_path, "w", encoding="utf-8") as output_file:
                output_file.write(f"{start}\t{end}\n")

            # Ground truth is used only to evaluate the result.
            true_start, true_end = load_pinpoint(h5_file, index)
            start_errors.append(abs(start - true_start))
            end_errors.append(abs(end - true_end))

            print(f"Trace {index}: {start}\t{end} (SAD={score})")

        if start_errors:
            print("\nBoundary error (absolute samples):")
            print(f"Mean start error: {np.mean(start_errors):.2f}")
            print(f"Mean end error:   {np.mean(end_errors):.2f}")
            print(f"Mean Error: {((np.mean(start_errors)+np.mean(end_errors))/2):.2f}")


if __name__ == "__main__":
    main()
