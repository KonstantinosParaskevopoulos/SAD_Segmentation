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

    #chunk_size = 100_000

    # Limit the number of elements processed per chunk
    MAX_CHUNK_ELEMENTS = 5_000_000

    chunk_size = max(
        1,
        MAX_CHUNK_ELEMENTS // template_length
    )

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

# def find_candidates(scores, stride, top_k):
#     indices = np.argpartition(scores, min(top_k, len(scores)) - 1)[
#         :min(top_k, len(scores))
#     ]

#     indices = indices[np.argsort(scores[indices])]

#     return [
#         (int(index * stride), int(scores[index]))
#         for index in indices
#     ]
def find_candidates(scores, stride, top_k):

    if stride <= 0:
        raise ValueError("Stride must be positive.")

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    if len(scores) == 0:
        return []

    k = min(top_k, len(scores))

    indices = np.argpartition(scores, k - 1)[:k]

    indices = indices[np.argsort(scores[indices])]

    return [
        (int(index * stride), int(scores[index]))
        for index in indices
    ]
# --------------------------------------------------
# Joint Boundary Selection
# --------------------------------------------------

# def select_boundaries(start_scores, end_scores, trace_length, template_length, stride, plot=False, trace_index=None):
#     start_candidates = find_candidates(
#         start_scores, stride, config.TOP_K #config.stride
#     )

#     end_candidates = find_candidates(
#         end_scores, stride, config.TOP_K #config.stride
#     )
    
#     # Plot SAD scores and candidate positions
#     if plot:
#         plot_dir = os.path.join(config.OUTPUT_DIR, "plots")
#         os.makedirs(plot_dir, exist_ok=True)

#         plot_sad_scores(
#             start_scores,
#             start_candidates,
#             stride,
#             f"Trace {trace_index} - Start Template",
#             os.path.join(plot_dir, f"trace_{trace_index}_start.pdf")
#         )

#         plot_sad_scores(
#             end_scores,
#             end_candidates,
#             stride,
#             f"Trace {trace_index} - End Template",
#             os.path.join(plot_dir, f"trace_{trace_index}_end.pdf")
#         )

#     start_median = max(float(np.median(start_scores)), 1.0)
#     end_median = max(float(np.median(end_scores)), 1.0)

#     best_pair = None
#     best_score = float("inf")

#     for start, start_sad in start_candidates:
#         for end_template_start, end_sad in end_candidates:

#             end = end_template_start + template_length #config.TEMPLATE_LENGTH

#             duration = end - start

#             if duration < config.MIN_CO_LENGTH:
#                 continue

#             if config.MAX_CO_LENGTH is not None and duration > config.MAX_CO_LENGTH:
#                 continue

#             if end > trace_length:
#                 continue

#             score = (
#                 start_sad / start_median +
#                 end_sad / end_median
#             )

#             if score < best_score:
#                 best_score = score
#                 best_pair = (start, end)

#     return best_pair

def select_boundaries(      # Latest Version End scans start after Start pinpoint
    start_scores, end_scores, trace_length,
    template_length, stride, plot=False, trace_index=None
):
    start_candidates = find_candidates(
        start_scores, stride, config.TOP_K
    )

    if not start_candidates:
        return None

    # Select the best start candidate
    start, start_sad = start_candidates[0]

    # Only consider end-template matches after the detected start
    valid_end_scores = end_scores.copy()

    # End-template start must be after the start-template match
    first_valid_index = (start + template_length + stride - 1) // stride

    valid_end_scores[:first_valid_index] = np.iinfo(
        valid_end_scores.dtype
    ).max
    
    plot_end_scores = end_scores.astype(float)
    plot_end_scores[:first_valid_index] = np.nan

    end_candidates = find_candidates(
        valid_end_scores, stride, config.TOP_K
    )

    if not end_candidates:
        return None

    best_pair = None
    best_score = float("inf")

    start_median = max(float(np.median(start_scores)), 1.0)
    end_median = max(float(np.median(end_scores)), 1.0)

    for end_template_start, end_sad in end_candidates:

        end = end_template_start + template_length
        duration = end - start

        if duration < config.MIN_CO_LENGTH:
            continue

        if (config.MAX_CO_LENGTH is not None and
                duration > config.MAX_CO_LENGTH):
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

    if plot:
        plot_dir = os.path.join(config.OUTPUT_DIR, "plots")
        os.makedirs(plot_dir, exist_ok=True)

        plot_sad_scores(
            start_scores,
            start_candidates,
            stride,
            f"Trace {trace_index} - Start Template",
            os.path.join(plot_dir, f"TL_{template_length}_trace_{trace_index}_start.pdf"),
            boundaries=best_pair
        )

        plot_sad_scores(
            plot_end_scores,
            end_candidates,
            stride,
            f"Trace {trace_index} - End Template",
            os.path.join(plot_dir, f"TL_{template_length}_trace_{trace_index}_end.pdf"),
            boundaries=best_pair
        )

    return best_pair


# Original Function Start and End scans start at 0 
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
            os.path.join(plot_dir, f"TL_{template_length}_trace_{trace_index}_start.pdf"),
        )

        plot_sad_scores(
            end_scores,
            end_candidates,
            stride,
            f"Trace {trace_index} - End Template",
            os.path.join(plot_dir, f"TL_{template_length}_trace_{trace_index}_end.pdf"),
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

def plot_sad_scores(scores, candidates, stride, title, output_file, boundaries=None):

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
    if boundaries is not None:
        ax.axvline(
            boundaries[0], color="green",
            linestyle="--", label="CO start"
        )
        ax.axvline(
            boundaries[1], color="purple",
            linestyle="--", label="CO end"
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


# def evaluate_results(h5, n_traces, output_dir=config.OUTPUT_DIR):
#     results = []

#     for index in range(n_traces):
#         # if index == config.REFERENCE_TRACE:
#         #     continue
#         # Load ground-truth boundaries
#         gt_start, gt_end = load_pinpoint(
#             h5, index, config.REFERENCE_PINPOINT
#         )

#         # Load detected boundaries
#         result_file = os.path.join(
#             #config.OUTPUT_DIR, f"trace_{index}.txt"
#             output_dir, f"trace_{index}.txt"
#         )
#         detected_start, detected_end = np.loadtxt(
#             result_file, delimiter="\t", ndmin=1
#         )

#         # Failed detection
#         if np.isnan(detected_start) or np.isnan(detected_end):
#             avg_error = np.nan
#             start_error = np.nan
#             end_error = np.nan
#             success = 0

#         else:
#             start_error = abs(detected_start - gt_start)
#             end_error = abs(detected_end - gt_end)
#             avg_error = (start_error + end_error) / 2
#             success = 1

#         results.append([
#             avg_error,
#             start_error,
#             end_error,
#             success
#         ])
#     results = np.array(results)
    
#     success_rate = np.mean(results[:, 3]) * 100
#     print(f"Detection success rate: {success_rate:.2f}%")
#     print(f"Successful detections: {int(np.sum(results[:, 3]))}/{n_traces}")

#     # Save metrics: average error, start error, end error
#     output_file = os.path.join(
#         #config.OUTPUT_DIR, "errors.txt"
#         output_dir, "errors.txt"
#     )

#     np.savetxt(
#         output_file,
#         results,
#         fmt="%.0f",
#         delimiter="\t"
#     )

#     return results


def evaluate_results(h5, trace_indices, output_dir=config.OUTPUT_DIR):
    results = []

    for index in trace_indices:
        # Load ground-truth boundaries using the ORIGINAL trace index
        gt_start, gt_end = load_pinpoint(
            h5, index, config.REFERENCE_PINPOINT
        )

        # Load detected boundaries using the ORIGINAL trace index
        result_file = os.path.join(
            output_dir, f"trace_{index}.txt"
        )

        detected_start, detected_end = np.loadtxt(
            result_file, delimiter="\t", ndmin=1
        )

        # Failed detection
        if np.isnan(detected_start) or np.isnan(detected_end):
            avg_error = np.nan
            start_error = np.nan
            end_error = np.nan
            success = 0

        else:
            start_error = abs(detected_start - gt_start)
            end_error = abs(detected_end - gt_end)
            avg_error = (start_error + end_error) / 2
            success = 1

        results.append([
            avg_error,
            start_error,
            end_error,
            success,
            index  # Preserve original trace index
        ])

    results = np.asarray(results)

    if len(results) == 0:
        raise ValueError("No traces available for evaluation.")

    success_rate = np.mean(results[:, 3]) * 100

    print(f"Detection success rate: {success_rate:.2f}%")
    print(
        f"Successful detections: "
        f"{int(np.sum(results[:, 3]))}/{len(trace_indices)}"
    )

    output_file = os.path.join(output_dir, "errors.txt")

    np.savetxt(
        output_file,
        results,
        fmt="%.0f",
        delimiter="\t",
        header="avg_error\tstart_error\tend_error\tsuccess\ttrace_index"
    )

    return results



# def plot_error_histogram(results):
#     # Select which metric to plot
#     PLOT_METRIC = "avg_error"

#     metrics = {
#         "avg_error": (0, "Average Boundary Error"),
#         "start_error": (1, "Start Boundary Error"),
#         "end_error": (2, "End Boundary Error")
#     }

#     if PLOT_METRIC not in metrics:
#         raise ValueError(f"Unknown metric: {PLOT_METRIC}")

#     column, label = metrics[PLOT_METRIC]
#     values = results[:, column]

#     # Ignore failed detections
#     values = values[np.isfinite(values)]

#     if len(values) == 0:
#         print("No valid errors available for plotting.")
#         return

#     fig, ax = plt.subplots(figsize=(10, 5))

#     ax.hist(values, bins=50)

#     ax.set_title(f"Histogram of {label}")
#     ax.set_xlabel(f"{label} (samples)")
#     ax.set_ylabel("Number of traces")
#     ax.grid(axis="y", alpha=0.3)

#     fig.tight_layout()

#     output_file = os.path.join(
#         config.OUTPUT_DIR,
#         f"{PLOT_METRIC}_histogram.pdf"
#     )

#     fig.savefig(output_file, format="pdf")
#     plt.close(fig)


def plot_error_histogram(results, template_length):

    # =========================
    # Plot configuration
    # =========================

    PLOT_METRIC = "avg_error"

    METRICS = {
        "avg_error": (0, "Average Boundary Error"),
        "start_error": (1, "Start Boundary Error"),
        "end_error": (2, "End Boundary Error")
    }

    NUM_BINS = 50
    PERCENTILE = 95
    FIGSIZE = (10, 5)

    BAR_COLOR = "steelblue"
    EDGE_COLOR = "black"
    GRID_ALPHA = 0.3

    MEAN_COLOR = "red"
    MEDIAN_COLOR = "green"
    PERCENTILE_COLOR = "darkorange"

    # =========================
    # Select metric
    # =========================

    if PLOT_METRIC not in METRICS:
        raise ValueError(f"Unknown metric: {PLOT_METRIC}")

    column, label = METRICS[PLOT_METRIC]

    values = results[:, column]
    values = values[np.isfinite(values)]

    if len(values) == 0:
        raise ValueError("No valid errors available for plotting.")

    # =========================
    # Calculate statistics
    # =========================

    mean_error = np.mean(values)
    median_error = np.median(values)
    percentile_error = np.percentile(values, PERCENTILE)

    success_rate = np.mean(results[:, 3]) * 100
    successful_detections = int(np.sum(results[:, 3]))
    total_traces = len(results)

    # =========================
    # Plot histogram
    # =========================

    fig, ax = plt.subplots(figsize=FIGSIZE)

    ax.hist(
        values,
        bins=NUM_BINS,
        color=BAR_COLOR,
        #edgecolor=EDGE_COLOR,
        alpha=0.85
    )

    ax.axvline(
        mean_error, color=MEAN_COLOR, linestyle="--",
        linewidth=2, label=f"Mean: {mean_error:.2f}"
    )

    ax.axvline(
        median_error, color=MEDIAN_COLOR, linestyle="-.",
        linewidth=2, label=f"Median: {median_error:.2f}"
    )

    ax.axvline(
        percentile_error, color=PERCENTILE_COLOR, linestyle=":",
        linewidth=2, label=f"{PERCENTILE}th percentile: {percentile_error:.2f}"
    )

    stats_text = (
        f"Detection success: {success_rate:.2f}% "
        f"({successful_detections}/{total_traces})\n"
        f"Mean: {mean_error:.2f}\n"
        f"Median: {median_error:.2f}\n"
        f"{PERCENTILE}th percentile: {percentile_error:.2f}"
    )

    ax.text(
        0.97, 0.7,
        stats_text,
        transform=ax.transAxes,
        verticalalignment="top",
        horizontalalignment="right",
        fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85)
    )

    ax.set_title(f"Histogram of {label} TL: {template_length}")
    ax.set_xlabel(f"{label} (samples)")
    ax.set_ylabel("Number of traces")

    ax.grid(axis="y", alpha=GRID_ALPHA)
    ax.legend()

    fig.tight_layout()

    output_file = os.path.join(
        config.OUTPUT_DIR,
        f"{PLOT_METRIC}_histogram{template_length}.pdf"
    )

    fig.savefig(output_file, format="pdf", bbox_inches="tight")
    plt.close(fig)

    print(f"Histogram saved to: {output_file}")
    print(f"Valid detections: {len(values)}/{total_traces}")
    print(f"Detection success rate: {success_rate:.2f}%")
    print(f"Mean error: {mean_error:.2f} samples")
    print(f"Median error: {median_error:.2f} samples")
    print(f"{PERCENTILE}th percentile: {percentile_error:.2f} samples")
