// vec_add.cl
__kernel void vec_add(__global const float* a,
                      __global const float* b,
                      __global float* c,
                      uint n)
{
    size_t gx = get_global_id(0);
    size_t gy = get_global_id(1);
    size_t gz = get_global_id(2);

    size_t sx = get_global_size(0);
    size_t sy = get_global_size(1);
    size_t sz = get_global_size(2);

    // Flatten 3D global id to 1D linear index
    size_t gid = gx + sx * (gy + sy * gz);

    if (gid < n) {
        c[gid] = a[gid] + b[gid];
    }
}
