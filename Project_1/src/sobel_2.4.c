// This will apply the sobel filter and return the PSNR between the golden sobel and the produced sobel
// sobelized image
#include <stdio.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>
#include <errno.h>

// LOOP UNROLLING j by 16 in the nested for loop of the sobel function

#define SIZE	4096
#define INPUT_FILE	"input.grey"
#define OUTPUT_FILE	"output_sobel.grey"
#define GOLDEN_FILE	"golden.grey"
#define RESULTS_FILE "measurements_2.4_def"  //PUT THE RIGHT SUFFIX FOR THE FILE

/* The horizontal and vertical operators to be used in the sobel filter */
char horiz_operator[3][3] = {{-1, 0, 1}, 
                             {-2, 0, 2}, 
                             {-1, 0, 1}};
char vert_operator[3][3] = {{1, 2, 1}, 
                            {0, 0, 0}, 
                            {-1, -2, -1}};

double sobel(unsigned char *input, unsigned char *output, unsigned char *golden);
int convolution2D(int posy, int posx, const unsigned char *input, char operator[][3]);

/* The arrays holding the input image, the output image and the output used *
 * as golden standard. The luminosity (intensity) of each pixel in the      *
 * grayscale image is represented by a value between 0 and 255 (an unsigned *
 * character). The arrays (and the files) contain these values in row-major *
 * order (element after element within each row and row after row. 			*/
unsigned char input[SIZE*SIZE], output[SIZE*SIZE], golden[SIZE*SIZE];


/* Implement a 2D convolution of the matrix with the operator */
/* posy and posx correspond to the vertical and horizontal disposition of the *
 * pixel we process in the original image, input is the input image and       *
 * operator the operator we apply (horizontal or vertical). The function ret. *
 * value is the convolution of the operator with the neighboring pixels of the*
 * pixel we process.			
 // LOOP INTER HERE: NO BIG DIFF											  */
int convolution2D(int posy, int posx, const unsigned char *input, char operator[][3]) {
	int i, j, res;
  
	res = 0;
	for (j = -1; j <= 1; j++) {
		for (i = -1; i <= 1; i++) {
			res += input[(posy + i)*SIZE + posx + j] * operator[i+1][j+1];
		}
	}
	return(res);
}


/* The main computational function of the program. The input, output and *
 * golden arguments are pointers to the arrays used to store the input   *
 * image, the output produced by the algorithm and the output used as    *
 * golden standard for the comparisons.									 */
double sobel(unsigned char *input, unsigned char *output, unsigned char *golden)
{
	double PSNR = 0, t;
	int i, j;
	unsigned int p;
	int res;
	struct timespec  tv1, tv2;
	FILE *f_in, *f_out, *f_golden;

	/* The first and last row of the output array, as well as the first  *
     * and last element of each column are not going to be filled by the *
     * algorithm, therefore make sure to initialize them with 0s.		 */
	memset(output, 0, SIZE*sizeof(unsigned char));
	memset(&output[SIZE*(SIZE-1)], 0, SIZE*sizeof(unsigned char));
	for (i = 1; i < SIZE-1; i++) {
		output[i*SIZE] = 0;
		output[i*SIZE + SIZE - 1] = 0;
	}

	/* Open the input, output, golden files, read the input and golden    *
     * and store them to the corresponding arrays.						  */
	f_in = fopen(INPUT_FILE, "r");
	if (f_in == NULL) {
		printf("File " INPUT_FILE " not found\n");
		exit(1);
	}
  
	f_out = fopen(OUTPUT_FILE, "wb");
	if (f_out == NULL) {
		printf("File " OUTPUT_FILE " could not be created\n");
		fclose(f_in);
		exit(1);
	}  
  
	f_golden = fopen(GOLDEN_FILE, "r");
	if (f_golden == NULL) {
		printf("File " GOLDEN_FILE " not found\n");
		fclose(f_in);
		fclose(f_out);
		exit(1);
	}    

	fread(input, sizeof(unsigned char), SIZE*SIZE, f_in);
	fread(golden, sizeof(unsigned char), SIZE*SIZE, f_golden);
	fclose(f_in);
	fclose(f_golden);
  
	/* This is the main computation. Get the starting time. */
	clock_gettime(CLOCK_MONOTONIC_RAW, &tv1);
	/* For each pixel of the output image */

    // LOOP INTERCHANGE HERE: WORKED
    // Mean: 4.26975
    // STD: 0.0842896
    // scaning line-wise first helps the
    // cache work better
    //UNROLING BY 16
    for(i=1; i<SIZE-1; i+=1 ) //last one is 4094
	{
        for(j=1; j<SIZE-16; j+=16)
		{ 
			/* Apply the sobel filter and calculate the magnitude *
			 * of the derivative.								  */
			p = pow(convolution2D(i, j, input, horiz_operator), 2) + 
				pow(convolution2D(i, j, input, vert_operator), 2);
			res = (int)sqrt(p);
			/* If the resulting value is greater than 255, clip it *
			 * to 255.											   */
			if (res > 255)
				output[i*SIZE + j] = 255;      
			else
				output[i*SIZE + j] = (unsigned char)res;


            /* Apply the sobel filter and calculate the magnitude *
			 * of the derivative.								  */
			p = pow(convolution2D(i, j+1, input, horiz_operator), 2) + 
				pow(convolution2D(i, j+1, input, vert_operator), 2);
			res = (int)sqrt(p);
			/* If the resulting value is greater than 255, clip it *
			 * to 255.											   */
			if (res > 255)
				output[i*SIZE + (j+1)] = 255;      
			else
				output[i*SIZE + (j+1)] = (unsigned char)res;

			/* Apply the sobel filter and calculate the magnitude *
			 * of the derivative.	                               */
			p = pow(convolution2D(i, j+2, input, horiz_operator), 2) + 
				pow(convolution2D(i, j+2, input, vert_operator), 2);
			res = (int)sqrt(p);
			/* If the resulting value is greater than 255, clip it *
			 * to 255.											   */
			if (res > 255)
				output[i*SIZE + (j+2)] = 255;      
			else
				output[i*SIZE + (j+2)] = (unsigned char)res;

			/* Apply the sobel filter and calculate the magnitude *
			 * of the derivative.	                               */
			p = pow(convolution2D(i, j+3, input, horiz_operator), 2) + 
				pow(convolution2D(i, j+3, input, vert_operator), 2);
			res = (int)sqrt(p);
			/* If the resulting value is greater than 255, clip it *
			 * to 255.											   */
			if (res > 255)
				output[i*SIZE + (j+3)] = 255;      
			else
				output[i*SIZE + (j+3)] = (unsigned char)res;

            /* Apply the sobel filter and calculate the magnitude *
			 * of the derivative.	                               */
			p = pow(convolution2D(i, j+4, input, horiz_operator), 2) + 
				pow(convolution2D(i, j+4, input, vert_operator), 2);
			res = (int)sqrt(p);
			/* If the resulting value is greater than 255, clip it *
			 * to 255.											   */
			if (res > 255)
				output[i*SIZE + (j+4)] = 255;      
			else
				output[i*SIZE + (j+4)] = (unsigned char)res;

            /* Apply the sobel filter and calculate the magnitude *
			 * of the derivative.	                               */
			p = pow(convolution2D(i, j+5, input, horiz_operator), 2) + 
				pow(convolution2D(i, j+5, input, vert_operator), 2);
			res = (int)sqrt(p);
			/* If the resulting value is greater than 255, clip it *
			 * to 255.											   */
			if (res > 255)
				output[i*SIZE + (j+5)] = 255;      
			else
				output[i*SIZE + (j+5)] = (unsigned char)res;

            /* Apply the sobel filter and calculate the magnitude *
			 * of the derivative.	                               */
			p = pow(convolution2D(i, j+6, input, horiz_operator), 2) + 
				pow(convolution2D(i, j+6, input, vert_operator), 2);
			res = (int)sqrt(p);
			/* If the resulting value is greater than 255, clip it *
			 * to 255.											   */
			if (res > 255)
				output[i*SIZE + (j+6)] = 255;      
			else
				output[i*SIZE + (j+6)] = (unsigned char)res;

            /* Apply the sobel filter and calculate the magnitude *
			 * of the derivative.	                               */
			p = pow(convolution2D(i, j+7, input, horiz_operator), 2) + 
				pow(convolution2D(i, j+7, input, vert_operator), 2);
			res = (int)sqrt(p);
			/* If the resulting value is greater than 255, clip it *
			 * to 255.											   */
			if (res > 255)
				output[i*SIZE + (j+7)] = 255;      
			else
				output[i*SIZE + (j+7)] = (unsigned char)res;

            /* Apply the sobel filter and calculate the magnitude *
			 * of the derivative.	                               */
			p = pow(convolution2D(i, j+8, input, horiz_operator), 2) + 
				pow(convolution2D(i, j+8, input, vert_operator), 2);
			res = (int)sqrt(p);
			/* If the resulting value is greater than 255, clip it *
			 * to 255.											   */
			if (res > 255)
				output[i*SIZE + (j+8)] = 255;      
			else
				output[i*SIZE + (j+8)] = (unsigned char)res;

            /* Apply the sobel filter and calculate the magnitude *
			 * of the derivative.	                               */
			p = pow(convolution2D(i, j+9, input, horiz_operator), 2) + 
				pow(convolution2D(i, j+9, input, vert_operator), 2);
			res = (int)sqrt(p);
			/* If the resulting value is greater than 255, clip it *
			 * to 255.											   */
			if (res > 255)
				output[i*SIZE + (j+9)] = 255;      
			else
				output[i*SIZE + (j+9)] = (unsigned char)res;

            /* Apply the sobel filter and calculate the magnitude *
			 * of the derivative.	                               */
			p = pow(convolution2D(i, j+10, input, horiz_operator), 2) + 
				pow(convolution2D(i, j+10, input, vert_operator), 2);
			res = (int)sqrt(p);
			/* If the resulting value is greater than 255, clip it *
			 * to 255.											   */
			if (res > 255)
				output[i*SIZE + (j+10)] = 255;      
			else
				output[i*SIZE + (j+10)] = (unsigned char)res;

            /* Apply the sobel filter and calculate the magnitude *
			 * of the derivative.	                               */
			p = pow(convolution2D(i, j+11, input, horiz_operator), 2) + 
				pow(convolution2D(i, j+11, input, vert_operator), 2);
			res = (int)sqrt(p);
			/* If the resulting value is greater than 255, clip it *
			 * to 255.											   */
			if (res > 255)
				output[i*SIZE + (j+11)] = 255;      
			else
				output[i*SIZE + (j+11)] = (unsigned char)res;

            /* Apply the sobel filter and calculate the magnitude *
			 * of the derivative.	                               */
			p = pow(convolution2D(i, j+12, input, horiz_operator), 2) + 
				pow(convolution2D(i, j+12, input, vert_operator), 2);
			res = (int)sqrt(p);
			/* If the resulting value is greater than 255, clip it *
			 * to 255.											   */
			if (res > 255)
				output[i*SIZE + (j+12)] = 255;      
			else
				output[i*SIZE + (j+12)] = (unsigned char)res;

            /* Apply the sobel filter and calculate the magnitude *
			 * of the derivative.	                               */
			p = pow(convolution2D(i, j+13, input, horiz_operator), 2) + 
				pow(convolution2D(i, j+13, input, vert_operator), 2);
			res = (int)sqrt(p);
			/* If the resulting value is greater than 255, clip it *
			 * to 255.											   */
			if (res > 255)
				output[i*SIZE + (j+13)] = 255;      
			else
				output[i*SIZE + (j+13)] = (unsigned char)res;

            /* Apply the sobel filter and calculate the magnitude *
			 * of the derivative.	                               */
			p = pow(convolution2D(i, j+14, input, horiz_operator), 2) + 
				pow(convolution2D(i, j+14, input, vert_operator), 2);
			res = (int)sqrt(p);
			/* If the resulting value is greater than 255, clip it *
			 * to 255.											   */
			if (res > 255)
				output[i*SIZE + (j+14)] = 255;      
			else
				output[i*SIZE + (j+14)] = (unsigned char)res;

            /* Apply the sobel filter and calculate the magnitude *
			 * of the derivative.	                               */
			p = pow(convolution2D(i, j+15, input, horiz_operator), 2) + 
				pow(convolution2D(i, j+15, input, vert_operator), 2);
			res = (int)sqrt(p);
			/* If the resulting value is greater than 255, clip it *
			 * to 255.											   */
			if (res > 255)
				output[i*SIZE + (j+15)] = 255;      
			else
				output[i*SIZE + (j+15)] = (unsigned char)res;

		}
		//the last ones too
		//but lets make it readable this time ;-)
        for(int k=4081; k<=4094; k++)
        {
            p = pow(convolution2D(i, k, input, horiz_operator), 2) + 
			    pow(convolution2D(i, k, input, vert_operator), 2);
		    res = (int)sqrt(p);
		    /* If the resulting value is greater than 255, clip it *
			* to 255.											   */
			if (res > 255)
				output[i*SIZE + (k)] = 255;      
			else
			    output[i*SIZE + (k)] = (unsigned char)res;
        }
	}

    // LOOP INTER HERE: FAILLLL
    // Mean: 6.96565
    // STD: 0.0195419
	/* Now run through the output and the golden output to calculate *
	 * the MSE and then the PSNR.									 */
	for (i=1; i<SIZE-1; i++) {
		for ( j=1; j<SIZE-1; j++ ) {
			t = pow((output[i*SIZE+j] - golden[i*SIZE+j]),2);
			PSNR += t;
		}
	}
  
	PSNR /= (double)(SIZE*SIZE);
	PSNR = 10*log10(65536/PSNR);

	/* This is the end of the main computation. Take the end time,  *
	 * calculate the duration of the computation and report it. 	*/
	clock_gettime(CLOCK_MONOTONIC_RAW, &tv2);
/*
	printf ("Total time = %10g seconds\n",
			(double) (tv2.tv_nsec - tv1.tv_nsec) / 1000000000.0 +
			(double) (tv2.tv_sec - tv1.tv_sec));
*/


	//writting out to a file instead of stdout
    FILE *file = fopen(RESULTS_FILE, "a");
    if (file == NULL) {
        perror("Failed to open file");
        return 1;
    }


    fprintf(file, "%g\n",
            (double) (tv2.tv_nsec - tv1.tv_nsec) / 1000000000.0 +
            (double) (tv2.tv_sec - tv1.tv_sec));

    // Close the file
    fclose(file);

  
	/* Write the output file */
	fwrite(output, sizeof(unsigned char), SIZE*SIZE, f_out);
	fclose(f_out);
  
	return PSNR;
}


int main(int argc, char* argv[])
{
	double PSNR;
	PSNR = sobel(input, output, golden);
	printf("%g\n", PSNR);
	//printf("PSNR of original Sobel and computed Sobel image: %g\n", PSNR);
	//printf("A visualization of the sobel filter can be found at " OUTPUT_FILE ", or you can run 'make image' to get the jpg\n");

	return 0;
}

