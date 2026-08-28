#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "timer.h"
#include <cuda.h>

#define SOFTENING 1e-9f  /* Will guard against denormals */
#define NUM_THREADS 1024
#define ITERS 10

typedef struct { float x, y, z, vx, vy, vz; } Body;

void randomizeBodies(float *data, int n) 
{
  for (int i = 0; i < n; i++) {
    data[i] = 2.0f * (rand() / (float)RAND_MAX) - 1.0f;
  }
}


__constant__ float dt; // global dt used in both kernels
__global__ void gpu_bodyForce_simple_kernel(Body *p, int n) 
{
  int idx = blockDim.x * blockIdx.x + threadIdx.x;

  if(idx < n)
  {
    float Fx = 0.0f; 
    float Fy = 0.0f; 
    float Fz = 0.0f;

    for (int j = 0; j < n; j++)
    {
      float dx = p[j].x - p[idx].x;
      float dy = p[j].y - p[idx].y;
      float dz = p[j].z - p[idx].z;
      float distSqr = dx*dx + dy*dy + dz*dz + SOFTENING;
      float invDist = 1.0f / sqrtf( distSqr);
      float invDist3 = invDist * invDist * invDist;

      Fx += dx * invDist3; 
      Fy += dy * invDist3; 
      Fz += dz * invDist3;
    }

    p[idx].vx += dt*Fx;
    p[idx].vy += dt*Fy; 
    p[idx].vz += dt*Fz;

  }
}


__global__ void gpu_integrate_position_kernel(Body* p, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        p[idx].x += p[idx].vx * dt;
        p[idx].y += p[idx].vy * dt;
        p[idx].z += p[idx].vz * dt;
    }
}


int main(const int argc, const char** argv) 
{
  double avgTime;
  double tElapsed = 0;
  cudaError_t err;
  dim3 num_blocks;
  double totalTime;
  int nBodies = 30000;
  if (argc > 1) 
    nBodies = atoi(argv[1]);
  const float dt_v = 0.01f; // time step
  const int nIters = ITERS;  // simulation iterations
  cudaMemcpyToSymbol(dt, &dt_v, sizeof(float)); //copy dt to globat memory
  int bytes = nBodies*sizeof(Body);
  // pinned
  float *buf;
  cudaHostAlloc((void**)&buf, bytes, cudaHostAllocDefault);
  Body *p = (Body*)buf;


  randomizeBodies(buf, 6*nBodies); // Init pos / vel data


  // Mem Alloc
  Body *gpu_p;
  cudaMalloc(&gpu_p, bytes);
  err = cudaGetLastError();
  if (err != cudaSuccess) 
  {
    printf("CUDA error(malloc): %s\n", cudaGetErrorString(err));
    goto free;
  }

  //Mem Copy
  cudaMemcpy(gpu_p, buf, bytes, cudaMemcpyHostToDevice);
  err = cudaGetLastError();
  if (err != cudaSuccess) 
  {
    printf("CUDA error(Memset, Memcpy 1): %s\n", cudaGetErrorString(err));
    goto free;
  }  


  // Calculate blocks
  if(nBodies % NUM_THREADS != 0)  
    num_blocks = dim3((nBodies / NUM_THREADS) + 1);
  else
    num_blocks = dim3(nBodies / NUM_THREADS);


  totalTime = 0.0;

  for(int iter = 1; iter <= nIters; iter++) 
  {
    StartTimer();


    gpu_bodyForce_simple_kernel<<<num_blocks, NUM_THREADS>>>(gpu_p, nBodies);


    err = cudaGetLastError();
    if (err != cudaSuccess) 
    {
      printf("CUDA error(kernel call 1): %s\n", cudaGetErrorString(err));
      goto free;
    }  

    gpu_integrate_position_kernel<<<num_blocks, NUM_THREADS>>>(gpu_p, nBodies); 

    err = cudaGetLastError();
    if (err != cudaSuccess) 
    {
      printf("CUDA error(kernel call 2): %s\n", cudaGetErrorString(err));
      goto free;
    }  


    tElapsed = GetTimer() / 1000.0;

    if (iter > 1) // First iter is warm up
      totalTime += tElapsed; 
    else // printing the result needs a transfer to host here
    {
      cudaMemcpy(buf, gpu_p, bytes, cudaMemcpyDeviceToHost);
      err = cudaGetLastError();
      if (err != cudaSuccess) 
      {
        printf("CUDA error(Memset, Memcpy 2): %s\n", cudaGetErrorString(err));
        goto free;
      }  

      // for evaluation print final positions to a file
      FILE *file = fopen("res_dt.txt", "w");
      if(file == NULL)
      {
        perror("Failed to open file");
        return -1;
      }

      for(int i=0; i<nBodies; i++)
        fprintf(file, "%.1lf %.1lf %.1lf\n", p[i].x, p[i].y, p[i].z);
      fclose(file);

      // count it 
      const double tElap = GetTimer() / 1000.0;

    }

  }

  // Show results
  avgTime = totalTime / (double)(nIters-1); 

  printf("%d Bodies: average %lff Billion Interactions / second\nComputation Time: %lf ms\n", nBodies, 1e-9 * nBodies * nBodies / avgTime, 1000*totalTime);

free:
  cudaFree(gpu_p);
  cudaFree(buf);
}
