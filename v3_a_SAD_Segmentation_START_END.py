import os
import h5py
import config
import argparse
import SAD_lib

# 2 Separate Templates based on the first & last N traces of the Reference CO execution
# 2 Separate SAD Sliding Window Passes:
#   - 1 to find the beginning
#   - 1 to find the end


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
        default=1,
        required=False,
        help="Template Sliding Window in Samples."
    )
    parser.add_argument(
    "-p", "--plot",
    action="store_true",
    help="Export SAD score plots to PDF."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=config.OUTPUT_DIR,
        help="Output directory for this run."
    )
    args = parser.parse_args()
    TEMPLATE_LENGTH=args.template_length
    STRIDE=args.stride
    OUTPUT_DIR = args.output_dir
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if args.plot:
        plot_dir = os.path.join(OUTPUT_DIR, "plots")
        os.makedirs(plot_dir, exist_ok=True)
    
    config.print_config(TEMPLATE_LENGTH, STRIDE)
    
    with h5py.File(config.HDF5_FILE, "r") as h5:

        n_traces = len(h5["data/traces"])

        start_template, end_template = SAD_lib.select_reference(h5, TEMPLATE_LENGTH)

        #for index in range(n_traces):
        # Exclude the reference trace from evaluation
        trace_indices = [
            index for index in range(n_traces)
            if index != config.REFERENCE_TRACE
        ]

        for index in trace_indices:
            trace = SAD_lib.load_trace(h5, index)

            start_scores = SAD_lib.calculate_sad(
                trace, start_template, STRIDE #config.STRIDE
            )

            end_scores = SAD_lib.calculate_sad(
                trace, end_template, STRIDE #config.STRIDE
            )

            boundaries = SAD_lib.select_boundaries(
                start_scores, end_scores, len(trace), TEMPLATE_LENGTH, STRIDE, args.plot, index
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
        #results = SAD_lib.evaluate_results(h5, n_traces, OUTPUT_DIR)
        results = SAD_lib.evaluate_results(h5, trace_indices, OUTPUT_DIR)
        SAD_lib.plot_error_histogram(results, TEMPLATE_LENGTH)
            


if __name__ == "__main__":
    main()
