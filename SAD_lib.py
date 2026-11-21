import os
import h5py
import numpy as np
import config
import argparse
import matplotlib.pyplot as plt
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

def select_reference_whole_CO(h5):
    trace = load_trace(h5, config.REFERENCE_TRACE)

    start, end = load_pinpoint(
        h5, config.REFERENCE_TRACE, config.REFERENCE_PINPOINT
    )
    
    template_length = end - start

    if config.JITTER != 0:
        rng = np.random.default_rng(config.RANDOM_SEED)
        start += rng.integers(-config.JITTER, config.JITTER + 1)
        end += rng.integers(-config.JITTER, config.JITTER + 1)
     

    start = max(0, start)
    end = min(len(trace), end)

    # if end - start < 2 * template_length: #config.TEMPLATE_LENGTH:
    #     raise ValueError("Selected CO is too short for both templates.")

    CO_template = trace[start:end].copy()  #config.TEMPLATE_LENGTH
    #end_template = trace[end - template_length:end].copy() #config.TEMPLATE_LENGTH

    return CO_template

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

def select_boundaries(start_scores, end_scores, trace_length, template_length, stride, plot=False, trace_index=None):
    start_candidates = find_candidates(
        start_scores, stride, config.TOP_K #config.stride
    )

    end_candidates = find_candidates(
        end_scores, stride, config.TOP_K #config.stride
    )
    
    # Plot SAD scores and candidate positions
    if plot:
        plot_dir = os.path.join(config.OUTPUT_DIR, "plots")
        os.makedirs(plot_dir, exist_ok=True)

        plot_sad_scores(
            start_scores,
            start_candidates,
            stride,
            f"Trace {trace_index} - Start Template",
            os.path.join(plot_dir, f"trace_{trace_index}_start.pdf")
        )

        plot_sad_scores(
            end_scores,
            end_candidates,
            stride,
            f"Trace {trace_index} - End Template",
            os.path.join(plot_dir, f"trace_{trace_index}_end.pdf")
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

def select_boundaries_dbg(start_scores, end_scores, trace_length, template_length, stride, plot=False, trace_index=None):
    start_candidates = find_candidates(
        start_scores, stride, config.TOP_K #config.stride
    )

    end_candidates = find_candidates(
        end_scores, stride, config.TOP_K #config.stride
    )
    
    # Plot SAD scores and candidate positions
    if plot:
        plot_dir = os.path.join(config.OUTPUT_DIR, "plots")
        os.makedirs(plot_dir, exist_ok=True)

        plot_sad_scores(
            start_scores,
            start_candidates,
            stride,
            f"Trace {trace_index} - Start Template",
            os.path.join(plot_dir, f"trace_{trace_index}_start.pdf")
        )

        plot_sad_scores(
            end_scores,
            end_candidates,
            stride,
            f"Trace {trace_index} - End Template",
            os.path.join(plot_dir, f"trace_{trace_index}_end.pdf")
        )

    start_median = max(float(np.median(start_scores)), 1.0)
    end_median = max(float(np.median(end_scores)), 1.0)

    best_pair = None
    best_score = float("inf")

    rejected_short = 0
    rejected_long = 0
    rejected_out_of_bounds = 0
    valid_pairs = 0

    for start, start_sad in start_candidates:
        for end_template_start, end_sad in end_candidates:

            end = end_template_start + template_length
            duration = end - start

            if duration < config.MIN_CO_LENGTH:
                rejected_short += 1
                continue

            if (config.MAX_CO_LENGTH is not None and
                    duration > config.MAX_CO_LENGTH):
                rejected_long += 1
                continue

            if end > trace_length:
                rejected_out_of_bounds += 1
                continue

            valid_pairs += 1

            score = (
                start_sad / start_median +
                end_sad / end_median
            )

            if score < best_score:
                best_score = score
                best_pair = (start, end)

    print(f"Rejected (too short): {rejected_short}")
    print(f"Rejected (too long): {rejected_long}")
    print(f"Rejected (out of bounds): {rejected_out_of_bounds}")
    print(f"Valid pairs: {valid_pairs}")

    return best_pair

# def select_boundaries_whole_CO(CO_scores, trace_length, template_length, stride):
#     # start_candidates = find_candidates(
#     #     start_scores, stride, config.TOP_K #config.stride
#     # )

#     # end_candidates = find_candidates(
#     #     end_scores, stride, config.TOP_K #config.stride
#     # )

#     CO_candidates = find_candidates(
#         CO_scores, stride, config.TOP_K #config.stride
#     )

#     #start_median = max(float(np.median(start_scores)), 1.0)
#     #end_median = max(float(np.median(end_scores)), 1.0)
#     median = max(float(np.median(CO_scores)), 1.0)
    
#     best_pair = None
#     best_score = float("inf")

#     #for start, start_sad in start_candidates:
#     for CO_template_start, CO_sad in CO_candidates:
#      end = CO_template_start + template_length #config.TEMPLATE_LENGTH
#      duration = end - CO_template_start #start
     
#      if duration < config.MIN_CO_LENGTH:
#             continue
#      if config.MAX_CO_LENGTH is not None and duration > config.MAX_CO_LENGTH:
#             continue
#      if end > trace_length:
#             continue
#      score = CO_sad / median #(
#         #     start_sad / start_median +
#         #     end_sad / end_median
#         # )
#      if score < best_score:
#             best_score = score
#             best_pair = (CO_template_start, end)

#     return best_pair

def select_boundaries_whole_CO(CO_scores, trace_length, template_length, stride, plot=False, trace_index=None):
    CO_candidates = find_candidates(
        CO_scores, stride, config.TOP_K #config.stride
    )

    
    # Plot SAD scores and candidate positions
    if plot:
        plot_dir = os.path.join(config.OUTPUT_DIR, "plots")
        os.makedirs(plot_dir, exist_ok=True)

        plot_sad_scores(
            CO_scores,
            CO_candidates,
            stride,
            f"Trace {trace_index} - Start Template",
            os.path.join(plot_dir, f"trace_{trace_index}_start.pdf")
        )

    if template_length < config.MIN_CO_LENGTH:
        return None

    if (config.MAX_CO_LENGTH is not None and
            template_length > config.MAX_CO_LENGTH):
        return None

    CO_candidates = find_candidates(
        CO_scores, stride, config.TOP_K
    )

    best_candidate = None
    best_score = float("inf")

    for CO_template_start, CO_sad in CO_candidates:

        start = CO_template_start
        end = start + template_length

        if end > trace_length:
            continue

        if CO_sad < best_score:
            best_score = CO_sad
            best_candidate = (start, end)

    return best_candidate

# --------------------------------------------------
# SAD Plot
# --------------------------------------------------

def plot_sad_scores(scores, candidates, stride, title, output_file):

    sample_indices = np.arange(len(scores)) * stride

    fig, ax = plt.subplots(figsize=(14, 5))

    # Plot all SAD scores
    ax.plot(
        sample_indices,
        scores,
        linewidth=0.8,
        label="SAD scores"
    )

    # Plot candidate matches
    if candidates:
        candidate_positions = [candidate[0] for candidate in candidates]
        candidate_scores = [candidate[1] for candidate in candidates]

        ax.scatter(
            candidate_positions,
            candidate_scores,
            color="red",
            marker="x",
            s=60,
            zorder=3,
            label="Selected candidates"
        )

        # Annotate candidate positions
        for i, (position, score) in enumerate(candidates):
            ax.annotate(
                str(i + 1),
                (position, score),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=8
            )

    ax.set_title(title)
    ax.set_xlabel("Sample index")
    ax.set_ylabel("SAD score")

    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    # Export to PDF
    fig.savefig(output_file, format="pdf", bbox_inches="tight")
    plt.close(fig)