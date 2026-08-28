#!/bin/bash

# init
rm res_*

INPUT_FILE="/srv/homes/shared/benchmarks/senator.pgm"
#INPUT_FILE="ship.pgm"
echo "$INPUT_FILE" >> ALL_RESULTS

# compile
    nvcc -D"V_CPU" main.cu -o a.out
    gcc -Wall -D"V_CPU" stats.c -o stats -lm

    echo "Running CPU version..."
    echo ""
    for i in {1..12}
    do
        echo "Execution $i of 12"
        echo ""
        ./a.out "$INPUT_FILE" "CPU_out.pgm"
        sleep 1
        echo ""

    done
    echo ""
    echo "Running stats.c..."
    echo "CPU:" >> ALL_RESULTS
    ./stats
    echo ""

for VERSION in NAIVE STRIDE ALL_T
do
    # compile
    nvcc -D"V_${VERSION}" main.cu -o a.out
    gcc -Wall -D"V_${VERSION}" stats.c -o stats -lm

    echo "Running $VERSION version..."
    echo ""
    for i in {1..12}
    do
        echo "Execution $i of 12"
        echo ""

        ./a.out "$INPUT_FILE" "${VERSION}_out.pgm"
        sleep 1
        echo ""

    done
    echo ""
    diff CPU_out.pgm ${VERSION}_out.pgm
    echo ""
    echo "Running stats.c..."
    echo "$VERSION:" >> ALL_RESULTS
    ./stats
    echo ""
done

rm CPU_out.pgm
rm ALL_T_out.pgm
rm STRIDE_out.pgm
rm NAIVE_out.pgm
rm stats
rm a.out
rm res*
