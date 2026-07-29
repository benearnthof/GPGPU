#include <iostream>
#include <math.h>

// To turn our add "kernel" into an actual kernel that can run on the GPU we simply
// add the __global__ specifier.
__global__
void add(int n, float *x, float *y) {
    // Note here that we pass in the length of our arrays n
    // How does this pattern generalize to CUDA? Why?
    // To parallelize our vector sum we can break the operation by strided addition
    // utilizing threadIdx and an offset variable (blockDim)
    int index = threadIdx.x;
    int stride = blockDim.x;
    for (int i=index; i<n; i+=stride)
        y[i] = x[i] + y[i];
}

int main(void) {
    int N = 1<<20; // 1 Million entries
    // allocate memory ahead of time
    float *x, *y, *sum;
    cudaMallocManaged(&x, N*sizeof(float));
    cudaMallocManaged(&y, N*sizeof(float));


    // initialize x and y arrays on the host
    for (int i = 0; i <N; i++) {
        x[i] = 1.0f;
        y[i] = 2.0f;
    }

    // execute our "kernel" function on the two arrays
    // observe that we change the number of threads per block to 256
    add<<<1, 256>>>(N, x, y);

    // Wait for GPU to finish execution before accessing the result from host
    cudaDeviceSynchronize();

    // check correctness
    float maxError = 0.0f;
    for (int i=0; i<N; i++) {
        maxError = fmax(maxError, fabs(y[i]-3.0f));
    }
    std::cout << "Max error: " << maxError << std::endl;

    // Free memory -> replace delete with cudaFree
    cudaFree(x);
    cudaFree(y);
    return 0;
}
