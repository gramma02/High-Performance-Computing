#!/bin/bash

# Set the path to the compiled C program
PROGRAM="./a.exe"  # Replace with your compiled C program's path

# Define the constant number and starting value for doubling
CONSTANT=16
START=128
LIMIT=16384
echo "All iterations completed."
# Function to run the program 12 times with the given inputs
run_program () {
    local num2=$1
    echo "Running program with input $CONSTANT and $num2"
    for ((i=1; i<=12; i++)); do
        echo "$CONSTANT $num2" | $PROGRAM
    done
}

# Main loop to run the program with doubling values
current=$START
while [ $current -le $LIMIT ]; do
    run_program $current
    current=$((current * 2))
done

echo "All iterations completed."