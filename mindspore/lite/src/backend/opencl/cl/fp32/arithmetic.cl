__kernel void Arithmetic(__global float *a,
                         __global float *b,
                         __global float *c,
                         const unsigned int n) {
    int id = get_global_id(0);
    //Make sure we do not go out of bounds
    if (id < n) {
        c[id] = a[id] + b[id];
    }
}
