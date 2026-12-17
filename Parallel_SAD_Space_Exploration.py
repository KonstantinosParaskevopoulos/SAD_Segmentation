
import os
import sys
import argparse
import subprocess
import numpy as np
import matplotlib.pyplot as plt
import config
from concurrent.futures import ThreadPoolExecutor, as_completed

# ==================================================
# Configuration
# ==================================================
MAX_WORKERS = 5
SAD_SCRIPT = "v3_a_SAD_Segmentation_START_END.py"
SAD_SCRIPT_FULL_CO = "v3_b_SAD_Segmentation_FULL_CO.py"

TEMPLATE_LENGTHS = [
    100,
    200,
    500,
    1000,
    2000,
    5000,
    10000,
    20000,
    50000,
    70000, # Half the CO length
    #100000 # Only for RD
]

STRIDE = 1

# Reference method results
OTHER_METHOD_MEAN_ERROR = 1500.0
OTHER_METHOD_TPR = 95.0

# Composite score configuration
ERROR_SCALE = 1000.0
ERROR_WEIGHT = 0.5
TPR_WEIGHT = 0.5

# Plot configuration
FIGSIZE = (10, 5)
GRID_ALPHA = 0.3

MEAN_COLOR = "steelblue"
TPR_COLOR = "steelblue"
REFERENCE_COLOR = "red"

# Output configuration
EXPLORATION_DIR = os.path.join(
    config.OUTPUT_DIR, "template_length_sweep"
)

RESULTS_FILE = os.path.join(
    EXPLORATION_DIR, "space_exploration.txt"
)


# ==================================================
# Execute SAD for each template length
# ==================================================

# def run_exploration():

#     os.makedirs(EXPLORATION_DIR, exist_ok=True)

#     all_results = []

#     for template_length in TEMPLATE_LENGTHS:

#         print("\n" + "=" * 50)
#         print(f"Template length: {template_length}")
#         print("=" * 50)

#         # Separate output directory for each run
#         run_dir = os.path.join(
#             EXPLORATION_DIR,
#             f"template_{template_length}"
#         )

#         os.makedirs(run_dir, exist_ok=True)

#         # Execute the SAD script
#         subprocess.run(
#             [
#                 sys.executable,
#                 SAD_SCRIPT,
#                 "-tl", str(template_length),
#                 "-s", str(STRIDE),
#                 "--output_dir", run_dir
#             ],
#             check=True
#         )

#         # Load evaluation results
#         errors_file = os.path.join(run_dir, "errors.txt")

#         results = np.loadtxt(
#             errors_file,
#             delimiter="\t",
#             ndmin=2
#         )

#         # Calculate mean error using successful detections only
#         avg_errors = results[:, 0]
#         valid_errors = avg_errors[np.isfinite(avg_errors)]

#         if len(valid_errors) > 0:
#             mean_error = np.mean(valid_errors)
#         else:
#             mean_error = np.nan

#         # Detection success rate
#         success = results[:, 3]

#         successful_detections = int(np.sum(success))
#         total_traces = len(results)

#         tpr = np.mean(success) * 100

#         # Composite score
#         if np.isfinite(mean_error):
#             error_quality = 1 / (
#                 1 + mean_error / ERROR_SCALE
#             )

#             score = (
#                 ERROR_WEIGHT * error_quality +
#                 TPR_WEIGHT * (tpr / 100)
#             )
#         else:
#             score = np.nan

#         all_results.append([
#             template_length,
#             mean_error,
#             tpr,
#             successful_detections,
#             total_traces,
#             score
#         ])

#         print(f"Mean error: {mean_error:.2f} samples")
#         print(f"Detection rate: {tpr:.2f}%")
#         print(f"Composite score: {score:.4f}")

#     all_results = np.array(all_results)

#     # Save all numerical results
#     np.savetxt(
#         RESULTS_FILE,
#         all_results,
#         delimiter="\t",
#         fmt=["%d", "%.2f", "%.2f", "%d", "%d", "%.5f"],
#         header=(
#             "template_length\tmean_error\tTPR\t"
#             "successful_detections\ttotal_traces\tscore"
#         ),
#         comments=""
#     )

#     print("\nSpace exploration completed.")
#     print(f"Results saved to: {RESULTS_FILE}")

#     return all_results


# ==================================================
# Plot results
# ==================================================

def plot_results(results):

    template_lengths = results[:, 0]
    mean_errors = results[:, 1]
    tpr_values = results[:, 2]
    scores = results[:, 5]

    # ----------------------------------------------
    # Plot 1: Mean error
    # ----------------------------------------------

    fig, ax = plt.subplots(figsize=FIGSIZE)

    ax.plot(
        template_lengths,
        mean_errors,
        marker="o",
        linewidth=2,
        color=MEAN_COLOR,
        label="SAD mean error"
    )

    ax.axhline(
        OTHER_METHOD_MEAN_ERROR,
        color=REFERENCE_COLOR,
        linestyle="--",
        linewidth=2,
        label=f"Other method: {OTHER_METHOD_MEAN_ERROR:.2f}"
    )

    ax.set_title("Mean Boundary Error vs Template Length")
    ax.set_xlabel("Template Length (samples)")
    ax.set_ylabel("Mean Boundary Error (samples)")

    ax.grid(alpha=GRID_ALPHA)
    ax.legend()

    fig.tight_layout()

    output_file = os.path.join(
        EXPLORATION_DIR,
        "mean_error_vs_template_length.pdf"
    )

    fig.savefig(output_file, format="pdf")
    plt.close(fig)

    # ----------------------------------------------
    # Plot 2: TPR
    # ----------------------------------------------

    fig, ax = plt.subplots(figsize=FIGSIZE)

    ax.plot(
        template_lengths,
        tpr_values,
        marker="o",
        linewidth=2,
        color=TPR_COLOR,
        label="SAD detection rate"
    )

    ax.axhline(
        OTHER_METHOD_TPR,
        color=REFERENCE_COLOR,
        linestyle="--",
        linewidth=2,
        label=f"Other method: {OTHER_METHOD_TPR:.2f}%"
    )

    ax.set_title("Detection Rate vs Template Length")
    ax.set_xlabel("Template Length (samples)")
    ax.set_ylabel("Detection Rate (%)")

    ax.set_ylim(0, 105)

    ax.grid(alpha=GRID_ALPHA)
    ax.legend()

    fig.tight_layout()

    output_file = os.path.join(
        EXPLORATION_DIR,
        "tpr_vs_template_length.pdf"
    )

    fig.savefig(output_file, format="pdf")
    plt.close(fig)

    # ----------------------------------------------
    # Best template length
    # ----------------------------------------------

    valid = np.isfinite(scores)

    if np.any(valid):
        best_index = np.argmax(scores[valid])

        valid_results = results[valid]
        best = valid_results[best_index]

        print("\n" + "=" * 50)
        print("BEST TEMPLATE LENGTH")
        print("=" * 50)
        print(f"Template length: {int(best[0])}")
        print(f"Mean error: {best[1]:.2f} samples")
        print(f"Detection rate: {best[2]:.2f}%")
        print(f"Composite score: {best[5]:.5f}")

    print("\nPlots saved in:")
    print(EXPLORATION_DIR)


def run_single_experiment(template_length):

    print(f"[START] Template length: {template_length}")

    # Separate output directory for each run
    run_dir = os.path.join(
        EXPLORATION_DIR,
        f"template_{template_length}"
    )

    os.makedirs(run_dir, exist_ok=True)

    # Limit potential numerical-library thread oversubscription
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"

    # Execute SAD script
    process = subprocess.run(
        [
            sys.executable,
            SAD_SCRIPT,
            "-tl", str(template_length),
            "-s", str(STRIDE),
            "--output_dir", run_dir
        ],
        capture_output=True,
        text=True,
        env=env
    )

    if process.returncode != 0:
        print(f"\n[ERROR] Template length: {template_length}")
        print(process.stdout)
        print(process.stderr)

        raise RuntimeError(
            f"SAD execution failed for template length {template_length}"
        )

    # Print the subprocess output after completion
    print(process.stdout)

    # Load evaluation results
    errors_file = os.path.join(run_dir, "errors.txt")

    results = np.loadtxt(
        errors_file,
        delimiter="\t",
        ndmin=2
    )

    # Mean error using successful detections only
    avg_errors = results[:, 0]
    valid_errors = avg_errors[np.isfinite(avg_errors)]

    if len(valid_errors) > 0:
        mean_error = np.mean(valid_errors)
    else:
        mean_error = np.nan

    # # Detection success rate
    # success = results[:, 3]

    # successful_detections = int(np.sum(success))
    # total_traces = len(results)

    # tpr = np.mean(success) * 100

    # # Composite score
    # if np.isfinite(mean_error):
    #     error_quality = 1 / (
    #         1 + mean_error / ERROR_SCALE
    #     )

    #     score = (
    #         ERROR_WEIGHT * error_quality +
    #         TPR_WEIGHT * (tpr / 100)
    #     )
    # else:
    #     score = np.nan

    # print(
    #     f"[DONE] Template length: {template_length} | "
    #     f"Mean error: {mean_error:.2f} | "
    #     f"TPR: {tpr:.2f}% | "
    #     f"Score: {score:.5f}"
    # )
    # Detection success rate
    success = results[:, 3].astype(bool)
    
    successful_detections = int(np.sum(success))
    total_traces = len(results)
    tpr = np.mean(success) * 100
    
    # Localization error: use the worse of the two boundaries
    start_errors = results[:, 1]
    end_errors = results[:, 2]
    
    boundary_errors = np.maximum(start_errors, end_errors)
    
    valid = (
        success &
        np.isfinite(boundary_errors)
    )
    
    # Conditional localization statistics (successful detections only)
    if np.any(valid):
        mean_error = np.mean(results[valid, 0])
        median_error = np.median(boundary_errors[valid])
        percentile_95 = np.percentile(boundary_errors[valid], 95)
    else:
        mean_error = np.nan
        median_error = np.nan
        percentile_95 = np.nan
    
    # Exponential localization score
    ERROR_SCALE = 10_000.0
    
    localization_quality = np.zeros(total_traces)
    
    localization_quality[valid] = np.exp(
        -boundary_errors[valid] / ERROR_SCALE
    )
    
    # Failed detections already have zero quality
    score = 100 * np.mean(localization_quality)
    
    print(f"Mean average boundary error: {mean_error:.2f}")
    print(f"Median worst-boundary error: {median_error:.2f}")
    print(f"95th percentile worst-boundary error: {percentile_95:.2f}")
    print(f"Detection rate: {tpr:.2f}%")
    print(f"Localization score: {score:.4f}")

    return [
        template_length,
        mean_error,
        tpr,
        successful_detections,
        total_traces,
        score
    ]


def run_exploration():

    os.makedirs(EXPLORATION_DIR, exist_ok=True)

    results_by_length = {}

    print(f"Starting space exploration with {MAX_WORKERS} workers.")
    print(f"Template lengths: {TEMPLATE_LENGTHS}")

    # Launch experiments concurrently
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:

        futures = {
            executor.submit(run_single_experiment, length): length
            for length in TEMPLATE_LENGTHS
        }

        for future in as_completed(futures):

            template_length = futures[future]

            try:
                result = future.result()
                results_by_length[template_length] = result

            except Exception as error:
                print(
                    f"[FAILED] Template length {template_length}: {error}"
                )

    # Restore original TEMPLATE_LENGTHS order,
    # keeping only successful experiments.
    all_results = np.array([
        results_by_length[length]
        for length in TEMPLATE_LENGTHS
        if length in results_by_length
    ])
    
    if len(all_results) == 0:
        raise RuntimeError("All experiments failed.")
    
    # Save successful results, even if some experiments failed.
    np.savetxt(
        RESULTS_FILE,
        all_results,
        delimiter="\t",
        fmt=["%d", "%.2f", "%.2f", "%d", "%d", "%.5f"],
        header=(
            "template_length\tmean_error\tTPR\t"
            "successful_detections\ttotal_traces\tscore"
        ),
        comments=""
    )
    
    failed = [
        length for length in TEMPLATE_LENGTHS
        if length not in results_by_length
    ]
    
    print("\nSpace exploration completed.")
    print(f"Successful experiments: {len(all_results)}/{len(TEMPLATE_LENGTHS)}")
    print(f"Results saved to: {RESULTS_FILE}")
    
    if failed:
        print(f"Failed template lengths: {failed}")
    
    return all_results

    # # Check that all experiments completed successfully
    # failed = [
    #     length for length in TEMPLATE_LENGTHS
    #     if length not in results_by_length
    # ]

    # if failed:
    #     raise RuntimeError(
    #         f"Space exploration failed for template lengths: {failed}"
    #     )

    # # Restore original TEMPLATE_LENGTHS order
    # all_results = np.array([
    #     results_by_length[length]
    #     for length in TEMPLATE_LENGTHS
    # ])

    # # Save numerical results
    # np.savetxt(
    #     RESULTS_FILE,
    #     all_results,
    #     delimiter="\t",
    #     fmt=["%d", "%.2f", "%.2f", "%d", "%d", "%.5f"],
    #     header=(
    #         "template_length\tmean_error\tTPR\t"
    #         "successful_detections\ttotal_traces\tscore"
    #     ),
    #     comments=""
    # )

    # print("\nSpace exploration completed.")
    # print(f"Results saved to: {RESULTS_FILE}")

    # return all_results



# ==================================================
# Main
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description="SAD template length space exploration."
    )

    parser.add_argument(
        "--plot_only",
        action="store_true",
        help="Only plot previously saved exploration results."
    )

    args = parser.parse_args()

    if args.plot_only:

        if not os.path.exists(RESULTS_FILE):
            raise FileNotFoundError(
                f"Results file not found: {RESULTS_FILE}"
            )

        results = np.loadtxt(
            RESULTS_FILE,
            delimiter="\t",
            skiprows=1,
            ndmin=2
        )

    else:
        results = run_exploration()

    plot_results(results)


if __name__ == "__main__":
    main()
