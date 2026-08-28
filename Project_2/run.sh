#!/bin/bash

################################################
# V_SEQ ########################################
################################################
sed -i "s/^#define V_.*/#define V_SEQ/" "kmeans.h"
#make OPTFLAGS="-fast"
make OPTFLAGS="-O3"
gcc -Wall stats.c -o stats -lm

echo "SEQUENTIAL_CODE:"
for i in {1..12}
do
    echo "Execution $i of 12"
    ./seq_main -o -b -n 2000 -i Image_data/texture17695.bin
    cp Image_data/texture17695.bin.cluster_centres correct.cluster_centress
    cp Image_data/texture17695.bin.membership correct.memberships

    sleep 1
done
echo "Running stats.c..."
echo "SEQUENTIAL_CODE" >> ALL_RESULTS
./stats




################################################
# V_PAR ########################################
################################################
sed -i "s/^#define V_.*/#define V_PAR/" "kmeans.h"
make OPTFLAGS="-qopenmp"
gcc -Wall stats.c -o stats -lm

echo "PARALLEL_CODE:"
export OMP_NUM_THREADS=1
echo "NUM_THREADS = 1"
rm measurements
for i in {1..12}
do
    echo "Execution $i of 12"
    ./seq_main -o -b -n 2000 -i Image_data/texture17695.bin
    echo "DIFF RESULTS:"
    diff correct.cluster_centress Image_data/texture17695.bin.cluster_centres
    diff correct.memberships Image_data/texture17695.bin.membership

    sleep 1
done
echo "Running stats.c..."
echo "PARALLEL_CODE" >> ALL_RESULTS
echo "NUM_THREADS = 1:" >> ALL_RESULTS
./stats


export OMP_NUM_THREADS=4
echo "NUM_THREADS = 4"
rm measurements
for i in {1..12}
do
    echo "Execution $i of 12"
    ./seq_main -o -b -n 2000 -i Image_data/texture17695.bin
    echo "DIFF RESULTS:"
    diff correct.cluster_centress Image_data/texture17695.bin.cluster_centres
    diff correct.memberships Image_data/texture17695.bin.membership

    sleep 1
done
echo "Running stats.c..."
echo "NUM_THREADS = 4:" >> ALL_RESULTS
./stats


export OMP_NUM_THREADS=8
echo "NUM_THREADS = 8"
rm measurements
for i in {1..12}
do
    echo "Execution $i of 12"
    ./seq_main -o -b -n 2000 -i Image_data/texture17695.bin
    echo "DIFF RESULTS:"
    diff correct.cluster_centress Image_data/texture17695.bin.cluster_centres
    diff correct.memberships Image_data/texture17695.bin.membership

    sleep 1
done
echo "Running stats.c..."
echo "NUM_THREADS = 8:" >> ALL_RESULTS
./stats


export OMP_NUM_THREADS=14
echo "NUM_THREADS = 14"
rm measurements
for i in {1..12}
do
    echo "Execution $i of 12"
    ./seq_main -o -b -n 2000 -i Image_data/texture17695.bin
    echo "DIFF RESULTS:"
    diff correct.cluster_centress Image_data/texture17695.bin.cluster_centres
    diff correct.memberships Image_data/texture17695.bin.membership

    sleep 1
done
echo "Running stats.c..."
echo "NUM_THREADS = 14:" >> ALL_RESULTS
./stats


export OMP_NUM_THREADS=28
echo "NUM_THREADS = 28"
rm measurements
for i in {1..12}
do
    echo "Execution $i of 12"
    ./seq_main -o -b -n 2000 -i Image_data/texture17695.bin
    echo "DIFF RESULTS:"
    diff correct.cluster_centress Image_data/texture17695.bin.cluster_centres
    diff correct.memberships Image_data/texture17695.bin.membership

    sleep 1
done
echo "Running stats.c..."
echo "NUM_THREADS = 28:" >> ALL_RESULTS
./stats


export OMP_NUM_THREADS=56
echo "NUM_THREADS = 56"
rm measurements
for i in {1..12}
do
    echo "Execution $i of 12"
    ./seq_main -o -b -n 2000 -i Image_data/texture17695.bin
    echo "DIFF RESULTS:"
    diff correct.cluster_centress Image_data/texture17695.bin.cluster_centres
    diff correct.memberships Image_data/texture17695.bin.membership

    sleep 1
done
echo "Running stats.c..."
echo "NUM_THREADS = 56:" >> ALL_RESULTS
./stats
