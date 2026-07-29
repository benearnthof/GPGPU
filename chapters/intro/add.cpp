#include <iostream>
#include <math.h>

// add elements of two arrays
void add(int n, float *x, float *y) {
    // Note here that we pass in the length of our arrays n
    // How does this pattern generalize to CUDA? Why?
    for (int i=0; i<n; i++)
        y[i] = x[i] + y[i];
}

int main(void) {
    int N = 1<<20; // 1 Million entries
    float *x = new float[N];
    float *y = new float[N];

    // initialize x and y arrays on the host
    for (int i = 0; i <N; i++) {
        x[i] = 1.0f;
        y[i] = 2.0f;
    }

    // execute our "kernel" function on the two arrays
    add(N, x, y);

    // check correctness
    float maxError = 0.0f;
    for (int i=0; i<N; i++) {
        maxError = fmax(maxError, fabs(y[i]-3.0f));
    }
    std::cout << "Max error: " << maxError << std::endl;

    // Free memory
    delete [] x;
    delete [] y;
    return 0;
}
