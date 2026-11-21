import os
import h5py
import config
import argparse
import SAD_lib

# 1 Template based on the whole Reference CO execution/
# 1 SAD Sliding Window Pass:
#   - The length of the template will also be the length of the COs the tool finds
# TODO Hasn't been Implemented yet



# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Create a smaller Chameleon HDF5 test dataset."
    )

    # parser.add_argument(
    #     "-tl", "--template_length",
    #     type=int,
    #     required=True,
    #     help="Template Length in Samples."
    # )

    parser.add_argument(
        "-s", "--stride",
        type=int,
        required=True,
        help="Template Sliding Window in Samples."
    )
    parser.add_argument(
        "-p", "--plot",
        action="store_true",
        help="Export SAD score plots to PDF."
    )

    args = parser.parse_args()
    #TEMPLATE_LENGTH=args.template_length
    STRIDE=args.stride

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    if args.plot:
        plot_dir = os.path.join(config.OUTPUT_DIR, "plots")
        os.makedirs(plot_dir, exist_ok=True)
    
    config.print_config(None , STRIDE)
    
    with h5py.File(config.HDF5_FILE, "r") as h5:

        n_traces = len(h5["data/traces"])

        CO_template = SAD_lib.select_reference_whole_CO(h5)
        TEMPLATE_LENGTH = len(CO_template)
        print(f"TEMPLATE LENGTH: {TEMPLATE_LENGTH}")
        for index in range(n_traces):

            trace = SAD_lib.load_trace(h5, index)

            CO_scores = SAD_lib.calculate_sad(
                trace, CO_template, STRIDE #config.STRIDE
            )

            boundaries = SAD_lib.select_boundaries_whole_CO(
                CO_scores, len(trace), TEMPLATE_LENGTH, STRIDE, args.plot, index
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
