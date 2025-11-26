// vecadd.cl
__kernel void vec_add(__global const float* A,
                      __global const float* B,
                      __global float* C,
                      const uint N)
{
    uint i = get_global_id(0);
    if (i < N) {
        C[i] = A[i] + B[i];
    }
}
