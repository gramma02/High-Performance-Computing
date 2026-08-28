#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// OPTIONS TO RUN: (NAIVE, SMART, STRIDE, CPU)
// IT WILL BE SET FROM THE COMPILER

// for the output file
#ifdef V_NAIVE
#define RESULTS_FILE "res_naive"
#endif

#ifdef V_SMART
#define RESULTS_FILE "res_smart"
#endif

#ifdef V_STRIDE
#define RESULTS_FILE "res_stride"
#endif

#ifdef V_CPU
#define RESULTS_FILE "res_cpu"
#endif

#ifdef V_ALL_T
#define RESULTS_FILE "res_all_t"
#endif


// This little code takes the file where the mesurements are written 
// and does calculate the mean and the std for every test

int main()
{
    double values[12];
    double mean = 0;
    double lowest = 1000000;
    double highest = 0;
    int low_idx = 0;
    int high_idx = 0;
    double var = 0;
    double std = 0;
    
    //read the mesurements
    FILE *file = fopen(RESULTS_FILE, "r");
    if (file == NULL) {
        perror("Failed to open file for reading");
        return 1;
    }

    // clean the outliers
    for(int i=0; i<12; i++)
    {
        fscanf(file, "%lf\n", &values[i]);
        if(values[i] < lowest)
        {
            low_idx = i;
            lowest = values[i];
        }

        if(values[i] > highest)
        {
            high_idx = i;
            highest = values[i];
        }
    }
    values[high_idx] = 0;
    values[low_idx] = 0;
    fclose(file);

    for(int i=0; i<12; i++)
        mean = mean + values[i];
    mean = mean / 10;
    printf("Mean: %g\n", mean);

    for(int i=0; i<12; i++)
    {
        if((i == high_idx) || (i == low_idx))
            continue;
        else
            var = pow(values[i] - mean, 2);
    }

    var = var / 10;
    std = sqrt(var);
    printf("STD: %g\n", std);

        // write results to a file too
        file = fopen("ALL_RESULTS", "a");
        if(file == NULL)
        {
            perror("Failed to open res file");
            return -1;
        }
        fprintf(file, RESULTS_FILE);
        fprintf(file, ":\n");
        fprintf(file, "Mean: %g\n", mean);
        fprintf(file, "STD: %g\n", std);
        fprintf(file, "\n\n");
        fclose(file);

    return 0;
}
