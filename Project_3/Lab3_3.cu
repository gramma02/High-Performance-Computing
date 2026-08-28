/*
* This sample implements a separable convolution 
* of a 2D image with an arbitrary filter.
*/
/*
Code for step 2 and testing step 3.
Max input size: 32x32 = 1024 witch is equal to the max number of threads
per block, so its no wonder this program cant execute with bigger images.
filter_size:  1       2       3       4
max_accuracy: 0.05    0.05    0.5     0.5
error:        0.00002%                0.0002%     
*/
#include <stdio.h>
#include <stdlib.h>

unsigned int filter_radius;

#define FILTER_LENGTH 	(2 * filter_radius + 1)
#define ABS(val)  	((val)<0.0 ? (-(val)) : (val))
#define accuracy  	0.5 


////////////////////////////////////////////////////////////////////////////////////
// CUDA KERNEL
////////////////////////////////////////////////////////////////////////////////////
__global__
void convolutionRowGPU(float *d_Dst, float *d_Src, float *d_Filter, int imageW, int imageH, int filterR)
{
  float sum = 0;
  int i = threadIdx.x+ blockDim.x * blockIdx.x; 
  int j = threadIdx.y+ blockDim.y * blockIdx.y; 
  for (int k = -filterR; k <= filterR; k++)
  {
    int d = i + k;

    if (d >= 0 && d < imageW)
      sum += d_Src[j * imageW + d] * d_Filter[filterR - k];
    
    d_Dst[j * imageW + i] = sum;
  }        
}

__global__
void convolutionColGPU(float *d_Dst, float *d_Src, float *d_Filter, int imageW, int imageH, int filterR)
{
  float sum = 0;
  int i = threadIdx.x+ blockDim.x * blockIdx.x; 
  int j = threadIdx.y+ blockDim.y * blockIdx.y; 
  
  for (int k = -filterR; k <= filterR; k++)
  {
    int d = j + k;

    if (d >= 0 && d < imageW)
      sum += d_Src[d * imageW + i] * d_Filter[filterR - k];
    
    d_Dst[j * imageW + i] = sum;
  }                 
}

////////////////////////////////////////////////////////////////////////////////
// Reference row convolution filter
////////////////////////////////////////////////////////////////////////////////
void convolutionRowCPU(float *h_Dst, float *h_Src, float *h_Filter, 
                       int imageW, int imageH, int filterR) {

  int x, y, k;
                      
  for (y = 0; y < imageH; y++) {
    for (x = 0; x < imageW; x++) {
      float sum = 0;

      for (k = -filterR; k <= filterR; k++) {
        int d = x + k;

        if (d >= 0 && d < imageW) {
          sum += h_Src[y * imageW + d] * h_Filter[filterR - k];
        }     

        h_Dst[y * imageW + x] = sum;
      }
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
      float sum = 0;

      for (k = -filterR; k <= filterR; k++) {
        int d = y + k;

        if (d >= 0 && d < imageH) {
          sum += h_Src[d * imageW + x] * h_Filter[filterR - k];
        }   
 
        h_Dst[y * imageW + x] = sum;
      }
    }
  }
    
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
    h_Filter    = (float *)malloc(FILTER_LENGTH * sizeof(float));
    h_Input     = (float *)malloc(imageW * imageH * sizeof(float));
    h_Buffer    = (float *)malloc(imageW * imageH * sizeof(float));
    GPU_OUT    = (float *)malloc(imageW * imageH * sizeof(float));
    h_OutputCPU = (float *)malloc(imageW * imageH * sizeof(float));

    // to 'h_Filter' apotelei to filtro me to opoio ginetai to convolution kai
    // arxikopoieitai tuxaia. To 'h_Input' einai h eikona panw sthn opoia ginetai
    // to convolution kai arxikopoieitai kai auth tuxaia.

    // memory alloc an GPU
    cudaMalloc((void**) &d_Input, imageW * imageH * sizeof(float));
    cudaMalloc((void**) &d_Output, imageW * imageH * sizeof(float));
    cudaMalloc((void**) &d_Filter, FILTER_LENGTH * sizeof(float));
    cudaMalloc((void**) &d_Buffer, imageH * imageH * sizeof(float));
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
      printf("CUDA error(malloc): %s\n", cudaGetErrorString(err));
      return -1;
    }

    srand(200);
    for (i = 0; i < FILTER_LENGTH; i++) {
        h_Filter[i] = (float)(rand() % 16);
    }

    for (i = 0; i < imageW * imageH; i++) {
        h_Input[i] = (float)rand() / ((float)RAND_MAX / 255) + (float)rand() / (float)RAND_MAX;
    }

    // transfer to device
    cudaMemcpy(d_Input, h_Input, imageW * imageW * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Filter, h_Filter, FILTER_LENGTH  * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Buffer, h_Buffer, imageW * imageW * sizeof(float), cudaMemcpyHostToDevice);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
      printf("CUDA error(memcopy): %s\n", cudaGetErrorString(err));
      return -1;
    }

    dim3 numBlocks(1,1);
    dim3 numThreads(imageH, imageW);

    // kernel call
    convolutionRowGPU<<<numBlocks,numThreads>>>(d_Buffer, d_Input, d_Filter, imageW, imageH, filter_radius); // convolution kata grammes
    //cudaDeviceSynchronize();
    convolutionColGPU<<<numBlocks,numThreads>>>(d_Output, d_Buffer, d_Filter, imageW, imageH, filter_radius); // convolution kata grammes
    err = cudaGetLastError();
    if (err != cudaSuccess) {
      printf("CUDA error(kernel): %s\n", cudaGetErrorString(err));
      return -1;
    }

    //transfer back the result
    cudaMemcpy(GPU_OUT, d_Output, imageW * imageW * sizeof(float), cudaMemcpyDeviceToHost); // put in the buffer save space


    // To parakatw einai to kommati pou ekteleitai sthn CPU kai me vash auto prepei na ginei h sugrish me thn GPU.
    printf("CPU computation...\n");
    convolutionRowCPU(h_Buffer, h_Input, h_Filter, imageW, imageH, filter_radius); // convolution kata grammes
    convolutionColumnCPU(h_OutputCPU, h_Buffer, h_Filter, imageW, imageH, filter_radius); // convolution kata sthles

  //  FILE *fd = fopen("res.txt", "w+");
  //  FILE *fd1 = fopen("resC.txt", "w+");

  //  fwrite(GPU_OUT, 256, 1,fd);
  //  fwrite(h_OutputCPU, 256, 1,fd1);

    // Kanete h sugrish anamesa se GPU kai CPU kai an estw kai kapoio apotelesma xeperna thn akriveia
    // pou exoume orisei, tote exoume sfalma kai mporoume endexomenws na termatisoume to programma mas  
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
