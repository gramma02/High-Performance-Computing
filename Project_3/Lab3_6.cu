/*
* This sample implements a separable convolution 
* of a 2D image with an arbitrary filter.
*/
/*
Code for step 2 and testing step 3.
Max input size: 32x32 = 1024 witch is equal to the max number of threads
per block, so its no wonder this program cant execute with bigger images.
filter_size:  1       2                 4               8           16          32          64          128             256         
max_accuracy: max   0.00000000005    0.0000000005    0.000000005 0.00000005     0.0000005      0.000005    0.0000005      0.000005   
*/
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
unsigned int filter_radius;

#define FILTER_LENGTH 	(2 * filter_radius + 1)
#define ABS(val)  	((val)<0.0 ? (-(val)) : (val))
#define accuracy  	1


////////////////////////////////////////////////////////////////////////////////////
// CUDA KERNEL
////////////////////////////////////////////////////////////////////////////////////
__global__
void convolutionRowGPU(double *d_Dst, double *d_Src, double *d_Filter, int imageW, int imageH, int filterR)
{
  double sum = 0;
  int i = threadIdx.x+ blockDim.x * blockIdx.x; 
  int j = threadIdx.y+ blockDim.y * blockIdx.y; 
  for (int k = -filterR; k <= filterR; k++)
  {
    int d = i + k;

    if (d >= 0 && d < imageW)
      sum += d_Src[j * imageW + d] * d_Filter[filterR - k];    
  }        
  d_Dst[j * imageW + i] = sum;
}

__global__
void convolutionColGPU(double *d_Dst, double *d_Src, double *d_Filter, int imageW, int imageH, int filterR)
{
  double sum = 0;
  int i = threadIdx.x+ blockDim.x * blockIdx.x; 
  int j = threadIdx.y+ blockDim.y * blockIdx.y; 
  
  for (int k = -filterR; k <= filterR; k++)
  {
    int d = j + k;

    if (d >= 0 && d < imageW)
      sum += d_Src[d * imageW + i] * d_Filter[filterR - k];
  }                 
    d_Dst[j * imageW + i] = sum;

}

////////////////////////////////////////////////////////////////////////////////
// Reference row convolution filter
////////////////////////////////////////////////////////////////////////////////
void convolutionRowCPU(double *h_Dst, double *h_Src, double *h_Filter, 
                       int imageW, int imageH, int filterR) {

  int x, y, k;
                      
  for (y = 0; y < imageH; y++) {
    for (x = 0; x < imageW; x++) {
      double sum = 0;

      for (k = -filterR; k <= filterR; k++) {
        int d = x + k;

        if (d >= 0 && d < imageW) {
          sum += h_Src[y * imageW + d] * h_Filter[filterR - k];
        }     

      }
      h_Dst[y * imageW + x] = sum;

    }
  }
        
}


////////////////////////////////////////////////////////////////////////////////
// Reference column convolution filter
////////////////////////////////////////////////////////////////////////////////
void convolutionColumnCPU(double *h_Dst, double *h_Src, double *h_Filter,
    			   int imageW, int imageH, int filterR) {

  int x, y, k;
  
  for (y = 0; y < imageH; y++) {
    for (x = 0; x < imageW; x++) {
      double sum = 0;

      for (k = -filterR; k <= filterR; k++) {
        int d = y + k;

        if (d >= 0 && d < imageH) {
          sum += h_Src[d * imageW + x] * h_Filter[filterR - k];
        }   
 
      }
      h_Dst[y * imageW + x] = sum;

    }
  }
    
}

int find_grid_size(int N){
  int res;

  res = sqrt(N*N / 1024);
  if(res < 1)
    return 1;
  return res;
}


////////////////////////////////////////////////////////////////////////////////
// Main program
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv) 

{

    clock_t start_cpu, end_cpu;
    double    *h_Filter,
    *h_Input,
    *h_Buffer,
    *h_OutputCPU,
    
    *d_Input, *d_Output, *d_Filter, *d_Buffer, *GPU_OUT;

    float milliseconds;
    int imageW;
    int imageH;
    double cpu_time;
    unsigned int i, Grid_Size;
    dim3 numThreads(32, 32);
    dim3 numBlocks;
	  printf("Enter filter radius : ");
	  scanf("%d", &filter_radius);

    // Ta imageW, imageH ta dinei o xrhsths kai thewroume oti einai isa,
    // dhladh imageW = imageH = N, opou to N to dinei o xrhsths.
    // Gia aplothta thewroume tetragwnikes eikones.  

    printf("Enter image size. Should be a power of two and greater than %d : ", FILTER_LENGTH);
    scanf("%d", &imageW);
    imageH = imageW;

    printf("Image Width x Height = %i x %i\n\n", imageW, imageH);
    printf("Allocating and initializing host arrays...\n");
    // Tha htan kalh idea na elegxete kai to apotelesma twn malloc...
    h_Filter    = (double *)malloc(FILTER_LENGTH * sizeof(double));
    h_Input     = (double *)malloc(imageW * imageH * sizeof(double));
    h_Buffer    = (double *)malloc(imageW * imageH * sizeof(double));
    GPU_OUT    = (double *)malloc(imageW * imageH * sizeof(double));
    h_OutputCPU = (double *)malloc(imageW * imageH * sizeof(double));

    // to 'h_Filter' apotelei to filtro me to opoio ginetai to convolution kai
    // arxikopoieitai tuxaia. To 'h_Input' einai h eikona panw sthn opoia ginetai
    // to convolution kai arxikopoieitai kai auth tuxaia.

    // memory alloc an GPU
    cudaMalloc((void**) &d_Input, imageW * imageH * sizeof(double));
    cudaMalloc((void**) &d_Output, imageW * imageH * sizeof(double));
    cudaMalloc((void**) &d_Filter, FILTER_LENGTH * sizeof(double));
    cudaMalloc((void**) &d_Buffer, imageH * imageH * sizeof(double));
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
      printf("CUDA error(malloc): %s\n", cudaGetErrorString(err));
      goto free;
    }

    srand(200);
    for (i = 0; i < FILTER_LENGTH; i++) {
        h_Filter[i] = (double)(rand() % 16);
    }

    for (i = 0; i < imageW * imageH; i++) {
        h_Input[i] = (double)rand() / ((double)RAND_MAX / 255) + (double)rand() / (double)RAND_MAX;
    }
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);


    // transfer to device
    cudaMemcpy(d_Input, h_Input, imageW * imageW * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Filter, h_Filter, FILTER_LENGTH  * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Buffer, h_Buffer, imageW * imageW * sizeof(double), cudaMemcpyHostToDevice);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
      printf("CUDA error(memcopy): %s\n", cudaGetErrorString(err));
      goto free;
    }


    Grid_Size = find_grid_size(imageH); 
    printf("THE GRID Size IS : %d\n", Grid_Size);
    // returns a integer OR 1 if the size is smaller than 1024
    numBlocks = dim3(Grid_Size,Grid_Size);
    numThreads = dim3(32, 32);
    // kernel call
    convolutionRowGPU<<<numBlocks,numThreads>>>(d_Buffer, d_Input, d_Filter, imageW, imageH, filter_radius); // convolution kata grammes
    err = cudaGetLastError();
    if (err != cudaSuccess) {
      printf("CUDA error(kernel1): %s\n", cudaGetErrorString(err));
      goto free;
    }
    convolutionColGPU<<<numBlocks,numThreads>>>(d_Output, d_Buffer, d_Filter, imageW, imageH, filter_radius); // convolution kata grammes
    err = cudaGetLastError();
    if (err != cudaSuccess) {
      printf("CUDA error(kernel2): %s\n", cudaGetErrorString(err));
      goto free;
    }

    //transfer back the result
    cudaMemcpy(GPU_OUT, d_Output, imageW * imageW * sizeof(double), cudaMemcpyDeviceToHost); // put in the buffer save space
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("GPU TIME IS : %.4f\n", milliseconds/1000);
    // To parakatw einai to kommati pou ekteleitai sthn CPU kai me vash auto prepei na ginei h sugrish me thn GPU.
    printf("CPU computation...\n");
    start_cpu = clock();
    convolutionRowCPU(h_Buffer, h_Input, h_Filter, imageW, imageH, filter_radius); // convolution kata grammes
    convolutionColumnCPU(h_OutputCPU, h_Buffer, h_Filter, imageW, imageH, filter_radius); // convolution kata sthles
    // Kanete h sugrish anamesa se GPU kai CPU kai an estw kai kapoio apotelesma xeperna thn akriveia
    // pou exoume orisei, tote exoume sfalma kai mporoume endexomenws na termatisoume to programma mas  
  
    end_cpu = clock();
    

    cpu_time = (double)(end_cpu - start_cpu) / CLOCKS_PER_SEC;
    printf("CPU Execution Time: %.6f seconds\n", cpu_time);
    for (int i = 0; i < imageW; i++)
    {
      for(int j=0; j< imageW; j++)
      {
        if(ABS( GPU_OUT[j * imageW + i] - h_OutputCPU[j * imageW + i]) > accuracy)
        {
          printf("LATHOS\n");
          printf("GPU vs CUP : %f vs %f\n", GPU_OUT[j * imageW + i], h_OutputCPU[j * imageW + i]);
          goto free;
        }
      }
    }
free:
    // free all the allocated memory
    free(h_OutputCPU);
    free(h_Buffer);
    free(h_Input);
    free(h_Filter);

    // cuda free
    cudaFree(d_Input);
    cudaFree(d_Output);
    cudaFree(d_Filter);
    cudaFree(d_Buffer);

    // Do a device reset just in case... Bgalte to sxolio otan ylopoihsete CUDA
    cudaDeviceReset();


    return 0;
}
