#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "timer.h"
#include <cuda.h>

#define SOFTENING 1e-9f  /* Will guard against denormals */
#define NUM_THREADS 1024
#define ITERS 10

// Struct of arrays
typedef struct { float *x, *y, *z, *vx, *vy, *vz; } Body;

void randomizeBodies(float *data, int n) 
{
  for (int i = 0; i < n; i++) {
    data[i] = 2.0f * (rand() / (float)RAND_MAX) - 1.0f;
  }
}


__global__ void gpu_bodyForce_simple_kernel(Body p, float dt, int n) 
{
  int idx = blockDim.x * blockIdx.x + threadIdx.x;

  if(idx < n)
  {
    float Fx = 0.0f; 
    float Fy = 0.0f; 
    float Fz = 0.0f;
    //unroll by 4
    for (int j = 0; j < n; j=j+2)
    {
      float dx1 = p.x[j] - p.x[idx];
      float dy1 = p.y[j] - p.y[idx];
      float dz1 = p.z[j] - p.z[idx];
      float distSqr = dx1*dx1 + dy1*dy1 + dz1*dz1 + SOFTENING;
      float invDist1 = 1.0f / sqrtf(distSqr);
      invDist1 = invDist1 * invDist1 * invDist1; // we need one less registor
      Fx += dx1 * invDist1  ; 
      Fy += dy1 * invDist1  ; 
      Fz += dz1 * invDist1  ; 

      float dx2 = p.x[j+1] - p.x[idx];
      float dy2 = p.y[j+1] - p.y[idx];
      float dz2 = p.z[j+1] - p.z[idx];
      distSqr = dx2*dx2 + dy2*dy2 + dz2*dz2 + SOFTENING;
      float invDist2 = 1.0f / sqrtf(distSqr);
      invDist2 = invDist2 * invDist2 * invDist2; // we need one less registor


      // we calculate the Fxyz one time at the end
      // we need less assigns but more registers
      Fx +=  dx2 * invDist2 ; 
      Fy +=  dy2 * invDist2 ; 
      Fz +=  dz2 * invDist2 ; 
    }

    p.vx[idx] += dt*Fx; 
    p.vy[idx] += dt*Fy; 
    p.vz[idx] += dt*Fz;
  }
}


__global__ void gpu_integrate_position_kernel(Body p, float dt, int n)
{
  int idx = blockDim.x * blockIdx.x + threadIdx.x;

  if(idx < n)
  {
    p.x[idx] += p.vx[idx]*dt;
    p.y[idx] += p.vy[idx]*dt;
    p.z[idx] += p.vz[idx]*dt;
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
  const float dt = 0.01f; // time step
  const int nIters = ITERS;  // simulation iterations

  int bytes = nBodies*sizeof(float)*6; //six float arrays
  // pinned
  float *buf;
  cudaHostAlloc((void**)&buf, bytes, cudaHostAllocDefault);

  // helper
  float *bufff;
  cudaHostAlloc((void**)&bufff, bytes, cudaHostAllocDefault);  

  Body p;

  //set the pointers
  p.x = buf;
  p.y = p.x + nBodies;
  p.z = p.y + nBodies;
  p.vx = p.z + nBodies;
  p.vy = p.vx + nBodies;
  p.vz = p.vy + nBodies;

  randomizeBodies(bufff, 6*nBodies); // Init pos / vel data

  // init real buffer with the same data as the array of structs
  for (int i = 0; i < nBodies; i++) 
  {
    p.x[i] = bufff[6 * i + 0];
    p.y[i] = bufff[6 * i + 1];
    p.z[i] = bufff[6 * i + 2];
    p.vx[i] = bufff[6 * i + 3];
    p.vy[i] = bufff[6 * i + 4];
    p.vz[i] = bufff[6 * i + 5];
  }    


  // Mem Alloc
  float *buf2;
  Body gpu_p;
  cudaMalloc(&buf2, bytes);
  err = cudaGetLastError();
  if (err != cudaSuccess) 
  {
    printf("CUDA error(malloc): %s\n", cudaGetErrorString(err));
    goto free;
  }


  //set the pointers
  gpu_p.x = buf2;
  gpu_p.y = gpu_p.x + nBodies;
  gpu_p.z = gpu_p.y + nBodies;
  gpu_p.vx = gpu_p.z + nBodies;
  gpu_p.vy = gpu_p.vx + nBodies;
  gpu_p.vz = gpu_p.vy + nBodies;


  //Mem Copy
  cudaMemcpy(buf2, buf, bytes, cudaMemcpyHostToDevice);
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
  cudaMemcpy(buf2, buf, bytes, cudaMemcpyHostToDevice);

  for(int iter = 1; iter <= nIters; iter++) 
  {
    StartTimer();

    //Mem Copy
    err = cudaGetLastError();
    if (err != cudaSuccess) 
    {
      printf("CUDA error(Memset, Memcpy 1): %s\n", cudaGetErrorString(err));
      goto free;
    }  
    // kernel launch
    gpu_bodyForce_simple_kernel<<<num_blocks, NUM_THREADS>>>(gpu_p, dt, nBodies); 
    err = cudaGetLastError();
    if (err != cudaSuccess) 
    {
      printf("CUDA error(kernel call 1): %s\n", cudaGetErrorString(err));
      goto free;
    }  
 
    gpu_integrate_position_kernel<<<num_blocks, NUM_THREADS>>>(gpu_p, dt, nBodies); 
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
      cudaMemcpy(buf, buf2, bytes, cudaMemcpyDeviceToHost);
      err = cudaGetLastError();
      if (err != cudaSuccess) 
      {
        printf("CUDA error(Memset, Memcpy 2): %s\n", cudaGetErrorString(err));
        goto free;
      }  

      // for evaluation print final positions to a file
      FILE *file = fopen("res_unroll_2.txt", "w");
      if(file == NULL)
      {
        perror("Failed to open file");
        return -1;
      }

      for(int i=0; i<nBodies; i++)
        fprintf(file, "%.1lf %.1lf %.1lf\n", p.x[i], p.y[i], p.z[i]);
      fclose(file);

      // count it 
      const double tElap = GetTimer() / 1000.0;
      printf("Copy back time: %.8f ms\n", 1000*(tElap-tElapsed));

    }

  }

  // Show results
  avgTime = totalTime / (double)(nIters-1); 

  printf("%d Bodies: average %lff Billion Interactions / second\nTotal Time: %lf ms\n", nBodies, 1e-9 * nBodies * nBodies / avgTime, 1000*totalTime);

free:
  cudaFree(buf2);
  cudaFree(buf);
}
