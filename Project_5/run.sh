#!/bin/bash

# Define the names of your programs (without extensions)
PROGRAM_NAMES=("nbody_tile_str" "nbody_unroll_2_reduce" "nbody_unroll_4_no_reduce" "nbody_unroll_8" "nbody_2_kernels" "nbody_interchange" "nbody_str" "nbody_unroll_4_reduse" "nbody" "nbody_global_dt" "nbody_tile_str_dt")

# File to store the results
RESULTS_FILE="results"

# Clear the results file
> "$RESULTS_FILE"

# Number of times to run each program
RUN_COUNT=12
PROGRAM_ARG=131072

# Loop through each program name
for PROGRAM in "${PROGRAM_NAMES[@]}"; do
    # Compile the program
    echo "Compiling $PROGRAM..."
    nvcc -I. -o "$PROGRAM" "$PROGRAM.cu"

    if [ $? -ne 0 ]; then
        echo "Compilation failed for $PROGRAM. Skipping execution." >> "$RESULTS_FILE"
        continue
    fi

    # Execute the program multiple times and append its output to the results file
    for ((i=1; i<=RUN_COUNT; i++)); do
        echo "Executing $PROGRAM (Run $i)..."
        echo "Output of $PROGRAM (Run $i):" >> "$RESULTS_FILE"
        ./$PROGRAM $PROGRAM_ARG >> "$RESULTS_FILE" 2>&1
        echo -e "\n---\n" >> "$RESULTS_FILE"
    done
done

# Notify the user
echo "All programs have been processed. Results are in $RESULTS_FILE."
