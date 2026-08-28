#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <errno.h>
#include <time.h>
#include <cuda.h>
#include <cuda_runtime.h>
#define BINS_NBR 256

// OPTIONS TO RUN: (NAIVE, STRIDE, ALL_T, CPU)
// IT WILL BE SET FROM THE COMPILER

// for the output file
#ifdef V_NAIVE
#define RESULTS_FILE "res_naive"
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



//PUT EVERY PIECE OF CODE IN ONE FILE TO BE MORE READABLE AND EASY TO TRANSFER WITHOUT ZIP
typedef struct{
    int w;
    int h;
    unsigned char * img;
} PGM_IMG;    

// read, write, free from file main
PGM_IMG read_pgm(const char * path){
    FILE * in_file;
    char sbuf[256];
    
    
    PGM_IMG result;
    int v_max;//, i;
    in_file = fopen(path, "r");
    if (in_file == NULL){
        printf("Input file not found!\n");
        exit(1);
    }
    
    fscanf(in_file, "%s", sbuf); /*Skip the magic number*/
    fscanf(in_file, "%d",&result.w);
    fscanf(in_file, "%d",&result.h);
    fscanf(in_file, "%d\n",&v_max);
    printf("Image size: %d x %d\n", result.w, result.h);
    

    result.img = (unsigned char *)malloc(result.w * result.h * sizeof(unsigned char));

        
    fread(result.img,sizeof(unsigned char), result.w*result.h, in_file);    
    fclose(in_file);
    
    return result;
}

void write_pgm(PGM_IMG img, const char * path){
    FILE * out_file;
    out_file = fopen(path, "wb");
    fprintf(out_file, "P5\n");
    fprintf(out_file, "%d %d\n255\n",img.w, img.h);
    fwrite(img.img,sizeof(unsigned char), img.w*img.h, out_file);
    fclose(out_file);
}

void free_pgm(PGM_IMG img)
{
    free(img.img);
    
}


/////////////////////////////////////////////////////////////////////
// for the CPU
/////////////////////////////////////////////////////////////////////
void histogram(int * hist_out, unsigned char * img_in, int img_size, int nbr_bin){
    int i;
    for ( i = 0; i < nbr_bin; i ++){
        hist_out[i] = 0;
    }

    for ( i = 0; i < img_size; i ++){
        hist_out[img_in[i]] ++;
    }
}

void histogram_equalization(unsigned char * img_out, unsigned char * img_in, 
                            int * hist_in, int img_size, int nbr_bin)
{
    int *lut = (int *)malloc(sizeof(int)*nbr_bin);
    int i, cdf, min, d;
    /* Construct the LUT by calculating the CDF */
    cdf = 0;
    min = 0;
    i = 0;
    while(min == 0){
        min = hist_in[i++];
    }
    d = img_size - min;
    for(i = 0; i < nbr_bin; i ++){
        cdf += hist_in[i];
        //lut[i] = (cdf - min)*(nbr_bin - 1)/d;
        lut[i] = (int)(((float)cdf - min)*255/d + 0.5);
        if(lut[i] < 0){
            lut[i] = 0;
        }
    }
    
    /* Get the result image */
    for(i = 0; i < img_size; i ++){
        if(lut[img_in[i]] > 255){
            img_out[i] = 255;
        }
        else{
            img_out[i] = (unsigned char)lut[img_in[i]];
        }
    }
}

PGM_IMG contrast_enhancement_g(PGM_IMG img_in)
{
    PGM_IMG result;
    int hist[256];
    
    result.w = img_in.w;
    result.h = img_in.h;
    result.img = (unsigned char *)malloc(result.w * result.h * sizeof(unsigned char));
    struct timespec  tv1, tv2;

    clock_gettime(CLOCK_MONOTONIC_RAW, &tv1);
    histogram(hist, img_in.img, img_in.h * img_in.w, 256);
    histogram_equalization(result.img,img_in.img,hist,result.w*result.h, 256);
    clock_gettime(CLOCK_MONOTONIC_RAW, &tv2);
    printf ("Total CPU time = %10g seconds\n",
			(double) (tv2.tv_nsec - tv1.tv_nsec) / 1000000000.0 +
			(double) (tv2.tv_sec - tv1.tv_sec));
    
    // write to a file
    FILE *file = fopen(RESULTS_FILE, "a");
    if (file == NULL)
        perror("Failed to open file");
    fprintf(file, "%10g\n", (double) (tv2.tv_nsec - tv1.tv_nsec) / 1000000000.0 +
			(double) (tv2.tv_sec - tv1.tv_sec));
    fclose(file);


    return result;
}

/////////////////////////////////////////////////////////////////////
// for the GPU
/////////////////////////////////////////////////////////////////////
// Rewrite the CPU functions for the GPU and run the same tests
// Kernels 


//smart try
__global__ void gpu_histogram_kernel_stride(int *hist_out, unsigned char *image, int image_size)
{
    int index = (blockIdx.x * blockDim.x) + threadIdx.x;

    // init local memo 
    __shared__ int priv_hist[256];
    priv_hist[threadIdx.x] = 0;
    __syncthreads();

    int stride = blockDim.x * gridDim.x;
    while(index < image_size)
    {
        int pixel_value = image[index];
        // count pixel in local memo
        atomicAdd(&priv_hist[pixel_value], 1);
        index += stride;
    }
    // wait for them to finish
    __syncthreads();
    // merge local hist with global one 
    atomicAdd(&hist_out[threadIdx.x], priv_hist[threadIdx.x]);
}


//naive kernel (somehow winner). Ι suppose due to Bursts the latency is hidden
__global__ void gpu_histogram_kernel_naive(int *hist_out, unsigned char *image, int image_size)
{
    int index = (blockIdx.x * blockDim.x) + threadIdx.x;
    if(index < image_size)
    {
        int pixel_value = image[index];
        // count pixel
        atomicAdd(&hist_out[pixel_value], 1);
    }
}

//this kernel will be called with 1024 threads and shared memo 
__global__ void gpu_histogram_kernel_all_threads(int *hist_out, unsigned char *image, int image_size)
{
    // threads to be 1024
    int index = (blockIdx.x * blockDim.x) + threadIdx.x;

    // init local memo 
    __shared__ int priv_hist[256];
    if(threadIdx.x < 256)
        priv_hist[threadIdx.x] = 0;

    __syncthreads();

    if(index < image_size)
    {
        int pixel_value = image[index];
        atomicAdd(&priv_hist[pixel_value], 1);
    }
    __syncthreads();

    if(threadIdx.x < 256) //divergence???
      atomicAdd(&hist_out[threadIdx.x], priv_hist[threadIdx.x]);
}



//contrast enhancement kernel
// __constant__ int gpu_lookup_table[256];


// Tried to put lut in the faster constant memory to avoid using cudaMalloc
// Somehow it didnt work out 
__global__ void gpu_image_transform_kernel(unsigned char *image_output, unsigned char *image_input, int image_size, int *gpu_lookup_table) 
{
    int index = (blockIdx.x * blockDim.x) + threadIdx.x;
    if(index < image_size)
    {
        int lookup_value = gpu_lookup_table[image_input[index]]; 
        image_output[index] = lookup_value;
    }
}

__global__ void CDF_kernel(int *histogram, int *lut, int image_size)
{
    int cdf=0, i=0;
    int d, min = 0;
    while(min == 0){
        min = histogram[i++];
    }
    d = image_size - min;
    for(i = 0; i < 256; i ++) 
    {
        cdf += histogram[i];
        //lut[i] = (cdf - min)*(nbr_bin - 1)/d;
        lut[i] = (int)(((float)cdf - min) * 255 / d + 0.5);
        if(lut[i] < 0)
            lut[i] = 0;
        else if(lut[i] > 255) // manage the upper bound too
            lut[i] = 255;

    }    
}


// all of them put together
PGM_IMG gpu_contrast_enhancement_g(PGM_IMG img_in)
{
    PGM_IMG result;
    cudaError_t err;
    result.w = img_in.w;
    result.h = img_in.h;

    // Use pinned memory. DONT FORGET TO FREE OUTSIDE OF FUNCTION
    cudaMallocHost((void**)&result.img, result.w * result.h * sizeof(unsigned char));
    err = cudaGetLastError();
    if (err != cudaSuccess) {
      printf("CUDA error(cudaMallocHost()): %s\n", cudaGetErrorString(err));
      return result; // free happens outside of this function
    }

    int image_size = img_in.h * img_in.w;
    int *gpu_hist_out;
    unsigned char *gpu_image_input;
    dim3 num_threads;
    dim3 num_blocks;
    unsigned char *gpu_image_output;
    int *gpu_lookup_table; //comment if use constant memo
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float milliseconds;
    // to malloc once and big
    unsigned char *gpu_imgIn_lut_histOut;
    size_t total_size = sizeof(unsigned char) * image_size + 2 * sizeof(int) * BINS_NBR; 
    

    // Alocate memory for the histogram calculation and for
    // Transforming the image which is the big job so use GPU for this
    cudaMalloc(&gpu_image_output, sizeof(unsigned char) * image_size);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
      printf("CUDA error(malloc in gpu_image_output): %s\n", cudaGetErrorString(err));
      goto free1;
    }
    // start the time. Output malloc not counted either on cpu or gpu 
    cudaEventRecord(start);

    // Do all the malloc needed in one request!
    // we dont do that for the gpu_image_output cause in needs to mot be measured
    cudaMalloc(&gpu_imgIn_lut_histOut, total_size);
    if (err != cudaSuccess) {
        printf("CUDA error(malloc for gpu_imgIn_lut_histOut): %s\n", cudaGetErrorString(err));
        goto free1;
    }
    // find where every piece of memory starts
    gpu_image_input = gpu_imgIn_lut_histOut;
    gpu_lookup_table = (int *)(gpu_imgIn_lut_histOut + sizeof(unsigned char) * image_size);
    gpu_hist_out = (int *)(gpu_lookup_table + BINS_NBR);

    // satrt doing real work
    //ASYNC MEMORY ALLOC, didn't performe better
    //cudaMemcpyAsync(gpu_image_input, img_in.img, image_size * sizeof(unsigned char), cudaMemcpyHostToDevice, stream1);

    cudaMemset(gpu_hist_out, 0, sizeof(int) * BINS_NBR);
    cudaMemcpy(gpu_image_input, img_in.img, sizeof(unsigned char) * image_size, cudaMemcpyHostToDevice);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
      printf("CUDA error(Memset, Memcpy 1): %s\n", cudaGetErrorString(err));
      goto free2;
    }  

    // calculate blockss for 256 threads (only naive kernel can run the same with all numthreads)
    num_threads = dim3(BINS_NBR);
    if(image_size % BINS_NBR != 0) 
        num_blocks = dim3((image_size / BINS_NBR) + 1); //for  the remaining pixels
    else
        num_blocks = dim3(image_size / BINS_NBR); //pixels product of threads

    // naive
#ifdef V_NAIVE
    gpu_histogram_kernel_naive<<<num_blocks, num_threads>>>(gpu_hist_out, gpu_image_input, image_size);
    err = cudaGetLastError();  
    if (err != cudaSuccess) {
      printf("CUDA error(Kernel): %s\n", cudaGetErrorString(err));
      goto free2;
    }    
#endif
    //stride
#ifdef V_STRIDE
    gpu_histogram_kernel_stride<<<num_blocks, num_threads>>>(gpu_hist_out, gpu_image_input, image_size);
    if (err != cudaSuccess) {
      printf("CUDA error(Kernel): %s\n", cudaGetErrorString(err));
      goto free2;
    }    
#endif
#ifdef V_ALL_T
    // recalculate!
    num_threads = dim3(1024);
    if(image_size % 1024 != 0) 
        num_blocks = dim3((image_size / 1024) + 1); //for  the remaining pixels
    else
        num_blocks = dim3(image_size / 1024); //pixels product of threads

    gpu_histogram_kernel_all_threads<<<num_blocks, num_threads>>>(gpu_hist_out, gpu_image_input, image_size);
    if (err != cudaSuccess) {
      printf("CUDA error(Kernel): %s\n", cudaGetErrorString(err));
      goto free2;
    }    
#endif

    ////////////// end of histogram calculation  //////////////
    ////////////// start histogram equalization  //////////////

    // because cdf needs computation to be serialised we use one thread to
    // calculate the cdf on the GPU just to avoid memory transfers but paying
    // the cost of ruuning a serial code slower that it would run on CPU.
    // The result ??? A tiny improvement
    CDF_kernel<<<1,1>>>(gpu_hist_out, gpu_lookup_table, image_size);

    // kernel launch blocks already calculated
    // (makes no diffference if the code of the above 
    // serial kenel was inside this one and executed by one thread)
    // recalculate!

    // Init the const memory, didn't perform well...
    //cudaMemcpyToSymbol(gpu_lookup_table_const, gpu_lookup_table, 256);

    gpu_image_transform_kernel<<<num_blocks, num_threads>>>(gpu_image_output, gpu_image_input, image_size, gpu_lookup_table);
    err = cudaGetLastError();  
    if (err != cudaSuccess) {
      printf("CUDA error(Kernel_Transform): %s\n", cudaGetErrorString(err));
      goto free1;
    }    
    cudaMemcpy(result.img, gpu_image_output, sizeof(unsigned char) * image_size, cudaMemcpyDeviceToHost);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
      printf("CUDA error (Memcpy 2): %s\n", cudaGetErrorString(err));
      goto free1;
    }   

free1:
    cudaFree(gpu_hist_out);
free2:
    cudaFree(gpu_imgIn_lut_histOut);

    //stop the time
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("Total GPU time = %10f seconds\n", milliseconds/1000);

    // write to a file
    FILE *file = fopen(RESULTS_FILE, "a");
    if (file == NULL)
        perror("Failed to open file");
    fprintf(file, "%10f\n", milliseconds/1000);
    fclose(file);


    return result;
  
}




/////////////////////////////////////////////////////////////////////
// testssssss
/////////////////////////////////////////////////////////////////////
void run_cpu_gray_test(PGM_IMG img_in, char *out_filename)
{
    //unsigned int timer = 0;
    PGM_IMG img_obuf;

    printf("Starting CPU processing...\n");

    img_obuf = contrast_enhancement_g(img_in);
 
    write_pgm(img_obuf, out_filename);
    free_pgm(img_obuf);
}

void run_gpu_test(PGM_IMG img_in, char *out_filename)
{
    PGM_IMG img_obuf;

    printf("Starting GPU processing...\n");

    img_obuf = gpu_contrast_enhancement_g(img_in);

    write_pgm(img_obuf, out_filename);
    //free_pgm(img_obuf);
    // if pinned memory is allocated by cuda need cuda free
    cudaFreeHost(img_obuf.img);
}


int main(int argc, char *argv[])
{

    PGM_IMG img_ibuf_g;

	if (argc != 3) 
    {
		printf("Run with input file name and output file name as arguments\n");
		exit(1);
	}
	
    printf("Running contrast enhancement for gray-scale images.\n");
    img_ibuf_g = read_pgm(argv[1]);

    // time is measured inside the functions
#ifdef V_CPU
    run_cpu_gray_test(img_ibuf_g, argv[2]);
#else
    run_gpu_test(img_ibuf_g, argv[2]);
#endif

    free_pgm(img_ibuf_g);
    // check for mistakes here or from cmd//

	return 0;
}