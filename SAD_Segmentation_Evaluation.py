
# import os
# import numpy as np
# import matplotlib.pyplot as plt
# import config


# # =========================
# # Plot configuration
# # =========================

# PLOT_METRIC = "avg_error"

# METRICS = {
#     "avg_error": (0, "Average Boundary Error"),
#     "start_error": (1, "Start Boundary Error"),
#     "end_error": (2, "End Boundary Error")
# }

# NUM_BINS = 50
# FIGSIZE = (10, 5)

# BAR_COLOR = "steelblue"
# EDGE_COLOR = "black"
# GRID_ALPHA = 0.3

# # =========================
# # Load results
# # =========================

# input_file = os.path.join(config.OUTPUT_DIR, "errors.txt")

# results = np.loadtxt(input_file, delimiter="\t", ndmin=2)

# if PLOT_METRIC not in METRICS:
#     raise ValueError(f"Unknown metric: {PLOT_METRIC}")

# column, label = METRICS[PLOT_METRIC]

# # Ignore failed detections (NaN values)
# values = results[:, column]
# values = values[np.isfinite(values)]

# if len(values) == 0:
#     raise ValueError("No valid errors available for plotting.")

# # =========================
# # Plot histogram
# # =========================

# fig, ax = plt.subplots(figsize=FIGSIZE)

# ax.hist(
#     values,
#     bins=NUM_BINS,
#     color=BAR_COLOR,
#     edgecolor=EDGE_COLOR,
#     alpha=0.85
# )

# ax.set_title(f"Histogram of {label}")
# ax.set_xlabel(f"{label} (samples)")
# ax.set_ylabel("Number of traces")

# ax.grid(axis="y", alpha=GRID_ALPHA)

# fig.tight_layout()

# output_file = os.path.join(
#     config.OUTPUT_DIR,
#     f"{PLOT_METRIC}_histogram.pdf"
# )

# fig.savefig(output_file, format="pdf", bbox_inches="tight")
# plt.close(fig)

# print(f"Histogram saved to: {output_file}")
# print(f"Valid detections: {len(values)}/{len(results)}")
# print(f"Mean error: {np.mean(values):.2f} samples")
# print(f"Median error: {np.median(values):.2f} samples")


import os
import numpy as np
import SAD_lib
import config
import argparse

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
        "--output_dir",
        type=str,
        default=config.OUTPUT_DIR,
        help="Output directory for this run."
    )

args = parser.parse_args()
TEMPLATE_LENGTH=args.template_length
OUTPUT_DIR = args.output_dir

input_file = os.path.join(OUTPUT_DIR, "errors.txt")

results = np.loadtxt(
    input_file,
    delimiter="\t",
    ndmin=2
)

SAD_lib.plot_error_histogram(results, TEMPLATE_LENGTH)
