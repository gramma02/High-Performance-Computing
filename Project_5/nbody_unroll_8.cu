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

    // unroll suppose 131072 bodies
    for (int j = 0; j < n; j=j+8)
    {
      float dx = p.x[j] - p.x[idx];
      float dy = p.y[j] - p.y[idx];
      float dz = p.z[j] - p.z[idx];
      float distSqr = dx*dx + dy*dy + dz*dz + SOFTENING;
      float invDist = 1.0f / sqrtf(distSqr);
      invDist = invDist * invDist * invDist; // we need one less registor

      Fx += dx * invDist;
      Fy += dy * invDist;
      Fz += dz * invDist;

      dx = p.x[j+1] - p.x[idx];
      dy = p.y[j+1] - p.y[idx];
      dz = p.z[j+1] - p.z[idx];
      distSqr = dx*dx + dy*dy + dz*dz + SOFTENING;
      invDist = 1.0f / sqrtf(distSqr);
      invDist = invDist * invDist * invDist; // we need one less registor

      Fx += dx * invDist;
      Fy += dy * invDist;
      Fz += dz * invDist;

      dx = p.x[j+2] - p.x[idx];
      dy = p.y[j+2] - p.y[idx];
      dz = p.z[j+2] - p.z[idx];
      distSqr = dx*dx + dy*dy + dz*dz + SOFTENING;
      invDist = 1.0f / sqrtf(distSqr);
      invDist = invDist * invDist * invDist; // we need one less registor

      Fx += dx * invDist;
      Fy += dy * invDist;
      Fz += dz * invDist;

      dx = p.x[j+3] - p.x[idx];
      dy = p.y[j+3] - p.y[idx];
      dz = p.z[j+3] - p.z[idx];
      distSqr = dx*dx + dy*dy + dz*dz + SOFTENING;
      invDist = 1.0f / sqrtf(distSqr);
      invDist = invDist * invDist * invDist; // we need one less registor

      Fx += dx * invDist;
      Fy += dy * invDist;
      Fz += dz * invDist;
      dx = p.x[j+4] - p.x[idx];
      dy = p.y[j+4] - p.y[idx];
      dz = p.z[j+4] - p.z[idx];
      distSqr = dx*dx + dy*dy + dz*dz + SOFTENING;
      invDist = 1.0f / sqrtf(distSqr);
      invDist = invDist * invDist * invDist; // we need one less registor

      Fx += dx * invDist;
      Fy += dy * invDist;
      Fz += dz * invDist;

      dx = p.x[j+5] - p.x[idx];
      dy = p.y[j+5] - p.y[idx];
      dz = p.z[j+5] - p.z[idx];
      distSqr = dx*dx + dy*dy + dz*dz + SOFTENING;
      invDist = 1.0f / sqrtf(distSqr);
      invDist = invDist * invDist * invDist; // we need one less registor
       // for loop executed by every thread
      // that has it own Fx, Fy, Fz   
      Fx += dx * invDist;
      Fy += dy * invDist;
      Fz += dz * invDist;

      dx = p.x[j+6] - p.x[idx];
      dy = p.y[j+6] - p.y[idx];
      dz = p.z[j+6] - p.z[idx];
      distSqr = dx*dx + dy*dy + dz*dz + SOFTENING;
      invDist = 1.0f / sqrtf(distSqr);
      invDist = invDist * invDist * invDist; // we need one less registor
      // for loop executed by every thread
      // that has it own Fx, Fy, Fz
      Fx += dx * invDist;
      Fy += dy * invDist;
      Fz += dz * invDist;
      // for loop executed by every thread
      // that has it own Fx, Fy, Fz
      dx = p.x[j+7] - p.x[idx];
      dy = p.y[j+7] - p.y[idx];
      dz = p.z[j+7] - p.z[idx];
      distSqr = dx*dx + dy*dy + dz*dz + SOFTENING;
      invDist = 1.0f / sqrtf(distSqr);
      invDist = invDist * invDist * invDist; // we need one less registor
      // for loop executed by every thread
      // that has it own Fx, Fy, Fz
      Fx += dx * invDist;
      Fy += dy * invDist;
      Fz += dz * invDist;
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

  // hope this works fine like this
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

  for(int iter = 1; iter <= nIters; iter++) 
  {
    StartTimer();

    // compute interbody forces on gpu with one kernel 
    //gpu_bodyForce_all_comp_kernel<<<num_blocks, NUM_THREADS>>>(gpu_p, dt, nBodies); 
    // or with two kernels (comment out tge above or theese two)
    gpu_bodyForce_simple_kernel<<<num_blocks, NUM_THREADS>>>(gpu_p, dt, nBodies); 
    err = cudaGetLastError();
    if (err != cudaSuccess) 
    {
      printf("CUDA error(kernel call 1): %s\n", cudaGetErrorString(err));
      goto free;
    }  

    // try to use a kernel instead of the for loop integrating position
    // this way not only is faster in computation but it SAVES US FROM DATA TRANSFERS!
    // Calling two different kernels sets a barrier and ensures correct computation order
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
      FILE *file = fopen("res_unr_8", "w");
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

    }

  }

  // Show results
  avgTime = totalTime / (double)(nIters-1); 

  printf("%d Bodies: average %lff Billion Interactions / second\nComputation Time: %lf ms\n", nBodies, 1e-9 * nBodies * nBodies / avgTime, 1000*totalTime);

free:
  cudaFree(bufff);
  cudaFree(buf2);
  cudaFree(buf);
}
