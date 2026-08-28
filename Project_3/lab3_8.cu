/*
* This sample implements a separable convolution 
* of a 2D image with an arbitrary filter.
*/
/*
Code for step 2 and testing step 3.
Max input size: 32x32 = 1024 witch is equal to the max number of threads
per block, so its no wonder this program cant execute with bigger images.
*/
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
unsigned int filter_radius;

#define FILTER_LENGTH 	(2 * filter_radius + 1)
#define ABS(val)  	((val)<0.0 ? (-(val)) : (val))
#define accuracy  	5


////////////////////////////////////////////////////////////////////////////////////
// CUDA KERNEL
////////////////////////////////////////////////////////////////////////////////////
__global__
void convolutionRowGPU(float *d_Dst, float *d_Src, float *d_Filter, int imageW, int imageH, int filterR)
{
  // threads are moved +R right
  // and +R down in the image
  float sum = 0;
  int i = threadIdx.x+ blockDim.x * blockIdx.x + filterR; 
  int j = threadIdx.y+ blockDim.y * blockIdx.y + filterR; 

  for (int k = -filterR; k <= filterR; k++)
  {
    int d = i + k;
    sum += d_Src[j * imageW + d] * d_Filter[filterR - k];

  }      
  d_Dst[j * imageW + i] = sum;
}

__global__
void convolutionColGPU(float *d_Dst, float *d_Src, float *d_Filter, int imageW, int imageH, int filterR)
{
  // threads are moved +R right
  // and R down in the image
  float sum = 0;
  int i = threadIdx.x+ blockDim.x * blockIdx.x + filterR; 
  int j = threadIdx.y+ blockDim.y * blockIdx.y + filterR;
  
  for (int k = -filterR; k <= filterR; k++)
  {
    int d = j + k;
    sum += d_Src[d * imageW + i] * d_Filter[filterR - k];
  }                 
  d_Dst[j * imageW + i] = sum;

}

////////////////////////////////////////////////////////////////////////////////
// Reference row convolution filter
////////////////////////////////////////////////////////////////////////////////
void convolutionRowCPU(float *h_Dst, float *h_Src, float *h_Filter, 
                       int imageW, int imageH, int filterR) {

  int x, y, k;
                      
  for (y = 0; y < imageH; y++) {
    for (x = 0; x < imageW; x++) {
      // if illegal go on
      if(y<filterR || y>=imageH-filterR || x<filterR || x>=imageW-filterR)
        continue;
      float sum = 0;

      for (k = -filterR; k <= filterR; k++) {
        int d = x + k;
        sum += h_Src[y * imageW + d] * h_Filter[filterR - k];

      }
      h_Dst[y * imageW + x] = sum;

    }
  }
        
}


////////////////////////////////////////////////////////////////////////////////
// Reference column convolution filter
////////////////////////////////////////////////////////////////////////////////
void convolutionColumnCPU(float *h_Dst, float *h_Src, float *h_Filter,
    			   int imageW, int imageH, int filterR) {

  int x, y, k;
  
  for (y = 0; y < imageH; y++) {
    for (x = 0; x < imageW; x++) {
      // if illegal go on
      if(y<filterR || y>=imageH-filterR || x<filterR || x>=imageW-filterR)
        continue;

      float sum = 0;

      for (k = -filterR; k <= filterR; k++) {
        int d = y + k;
        sum += h_Src[d * imageW + x] * h_Filter[filterR - k];
 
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
    float
    *h_Filter,
    *h_Input,
    *h_Buffer,
    *h_OutputCPU,
    *d_Input, *d_Output, *d_Filter, *d_Buffer, *GPU_OUT;
    float milliseconds = 0;
    int Grid_Size = 0;
    dim3 numThreads, numBlocks;
    clock_t  end_cpu, start_cpu;
    float cpu_time;
    cudaError_t err;

    int imageW;
    int imageH;
    unsigned int i;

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


    // padding need bigger matrices
    imageW = imageW + 2*filter_radius;
    imageH = imageW;

    // mallocs
    h_Filter    = (float *)malloc(FILTER_LENGTH * sizeof(float));
    if (!h_Filter) 
    {
        printf("Error allocating h_Filter\n");
        goto h_F;
    }
    h_Input     = (float *)malloc(imageW * imageH * sizeof(float));
    if (!h_Input) 
    {
        printf("Error allocating h_Input\n");
        goto h_In;
    }
    h_Buffer    = (float *)malloc(imageW * imageH * sizeof(float));
    if (!h_Buffer) 
    {
        printf("Error allocating h_Buffer\n");
        goto h_buf;
    }
    GPU_OUT    = (float *)malloc(imageW * imageH * sizeof(float));
    if (!GPU_OUT) 
    {
        printf("Error allocating GPU_OUT\n");
        goto gpu_o;
    }
    h_OutputCPU = (float *)malloc(imageW * imageH * sizeof(float));
    if (!h_OutputCPU) 
    {
        printf("Error allocating h_OutputCPU\n");
        goto h_o_cpu;
    }
    

    // to 'h_Filter' apotelei to filtro me to opoio ginetai to convolution kai
    // arxikopoieitai tuxaia. To 'h_Input' einai h eikona panw sthn opoia ginetai
    // to convolution kai arxikopoieitai kai auth tuxaia.

    // memory alloc an GPU
    cudaMalloc((void**) &d_Input, imageW * imageH * sizeof(float));
    err = cudaGetLastError();
    if (err != cudaSuccess) {
      printf("CUDA error(malloc d_Input): %s\n", cudaGetErrorString(err));
      goto d_in; 
    }
    cudaMalloc((void**) &d_Output, imageW * imageH * sizeof(float));
    err = cudaGetLastError();
    if (err != cudaSuccess) {
      printf("CUDA error(malloc d_Output): %s\n", cudaGetErrorString(err));
      goto d_out; 
    }
    cudaMalloc((void**) &d_Filter, FILTER_LENGTH * sizeof(float));
    err = cudaGetLastError();
    if (err != cudaSuccess) {
      printf("CUDA error(malloc d_Filter): %s\n", cudaGetErrorString(err));
      goto d_filt; 
    }
    cudaMalloc((void**) &d_Buffer, imageH * imageH * sizeof(float));
    err = cudaGetLastError();
    if (err != cudaSuccess) {
      printf("CUDA error(malloc d_Buffer): %s\n", cudaGetErrorString(err));
      goto d_buf; 
    }
    
    
    // initiallize padded matrix 
    srand(200);
    for (i = 0; i < FILTER_LENGTH; i++) {
        h_Filter[i] = (float)(rand() % 16);
    }

    for (i = 0; i < imageH; i++) 
    {
      for (int j = 0; j<imageW; j++)
      {
        // if on the edge put it zero
        if(i<filter_radius || i>=imageH-filter_radius || j<filter_radius || j>=imageW-filter_radius)
          h_Input[i*imageW + j] = 0;
        else
        h_Input[i*imageW + j] = (float)rand() / ((float)RAND_MAX / 255) + (float)rand() / (float)RAND_MAX;
      }
    }


    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);


    // transfer to device
    cudaMemcpy(d_Input, h_Input, imageW * imageW * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Filter, h_Filter, FILTER_LENGTH  * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Buffer, h_Buffer, imageW * imageW * sizeof(float), cudaMemcpyHostToDevice);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
      printf("CUDA error(memcopy): %s\n", cudaGetErrorString(err));
      goto free;
    }

    // PROSOSXH! Threads are as many as the internall image.
    Grid_Size = find_grid_size(imageH - 2*filter_radius); 
    printf("THE GRID S IS : %d\n", Grid_Size);
    
    numBlocks = dim3(Grid_Size,Grid_Size);
    if(Grid_Size > 1)
        numThreads = dim3(32, 32);
    else
        numThreads = dim3(imageH  - 2*filter_radius,imageW  - 2*filter_radius);
    // kernel call
    convolutionRowGPU<<<numBlocks,numThreads>>>(d_Buffer, d_Input, d_Filter, imageW, imageH, filter_radius); // convolution kata grammes
    //cudaDeviceSynchronize();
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
    cudaMemcpy(GPU_OUT, d_Output, imageW * imageW * sizeof(float), cudaMemcpyDeviceToHost); // put in the buffer save space
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    //float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("GPU TIME IS : %.4f  \n", milliseconds/1000);

    // To parakatw einai to kommati pou ekteleitai sthn CPU kai me vash auto prepei na ginei h sugrish me thn GPU.
    printf("CPU computation...\n");
    start_cpu = clock();
    convolutionRowCPU(h_Buffer, h_Input, h_Filter, imageW, imageH, filter_radius); // convolution kata grammes
    convolutionColumnCPU(h_OutputCPU, h_Buffer, h_Filter, imageW, imageH, filter_radius); // convolution kata sthles
    end_cpu = clock();

    // Kanete h sugrish anamesa se GPU kai CPU kai an estw kai kapoio apotelesma xeperna thn akriveia
    // pou exoume orisei, tote exoume sfalma kai mporoume endexomenws na termatisoume to programma mas  
    cpu_time = (float)(end_cpu - start_cpu) / CLOCKS_PER_SEC;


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

    // cuda free
d_buf:
    cudaFree(d_Buffer);
d_filt:
    cudaFree(d_Filter);
d_out:
    cudaFree(d_Output);
d_in:
    cudaFree(d_Input);
    
    // free all the allocated memory
h_o_cpu:
    free(h_OutputCPU);
gpu_o:
    free(GPU_OUT);
h_buf:
    free(h_Buffer);
h_In:
    free(h_Input);
h_F:
    free(h_Filter);

    // Do a device reset just in case... Bgalte to sxolio otan ylopoihsete CUDA
    cudaDeviceReset();
    return 0;
}
