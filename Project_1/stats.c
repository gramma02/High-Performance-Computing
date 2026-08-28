#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#define INPUT_FILE	"Lab1/measurements_orig_def"  //PUT THE RIGHT SUFFIX FOR THE FILE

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
    FILE *file = fopen(INPUT_FILE, "r");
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

    return 0;
}
