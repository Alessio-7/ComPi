__kernel void initial(
                __global float2* result,
                int width,
                int height)
{
	int it = get_global_id(0);
    float2 uv = (float2) (-0.5 + ((float) (it%width))/(width-1.), 0.5 - ((float) ((it-(it%width)) / width))/(height-1.));

    result[it] = uv;
}

__kernel void next(
                __global float2* result,
                __global float2* mat,
                int matLen)
{
    int it = get_global_id(0);
    result[it] = mat[it]*1.01f;
}

__kernel void draw(
                __global float* result,
                __global float2* mat,
                int matLen,
                int width,
                int height)
{
    int it = get_global_id(0);
    result[it] = sin(length(mat[it]));
}
