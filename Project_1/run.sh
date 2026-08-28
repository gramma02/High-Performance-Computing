#!/bin/bash
# Before running this script that executes the right sobel
# version and collects the stats make sure to have updated
# the defines of sobel and stats code with the right    
# measurements_{version}_{compiler} text file name.

# Run make to compile sobel
make

# Extract the executable name from the Makefile
EXECUTABLE=$(grep "^EXECUTABLES" makefile | awk -F "= " '{print $2}')

# Execute the sobel executable 12 times with a 5-second delay
for i in {1..12}
do
    echo "Execution $i of $EXECUTABLE"
    ./$EXECUTABLE
    sleep 10
done

# Compile and run stats.c
echo "Compiling and running stats.c..."
cd ..
gcc -Wall stats.c -o stats -lm
./stats

echo ""

