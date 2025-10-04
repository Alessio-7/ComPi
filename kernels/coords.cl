__kernel void uvCoords(
                __global float2* result,
                int width,
                int height)
{
	int it = get_global_id(0);
    float2 uv = (float2) ( ((float) (it%width))/(width-1.), ((float) ((it-(it%width)) / width))/(height-1.));

    result[it] = uv;
}

__kernel void intCoords(
                __global int2* result,
                int width,
                int height)
{
	int it = get_global_id(0);
    int2 uv = (int2) ( (it%width), ((int)(it-(it%width))/width));

    result[it] = uv;
}

__kernel void itCoords(
                __global int2* result,
                int width,
                int height)
{
	int it = get_global_id(0);
    int2 uv = (int2) ( it, 0);

    result[it] = uv;
}