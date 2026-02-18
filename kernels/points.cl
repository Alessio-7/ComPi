#define pi 3.14f

__kernel void initial(
                __global float2* result,
                int width,
                int height)
{
	int it = get_global_id(0);
    float theta = 2*pi/(width*height);
    float l = 0.2f;

    result[it] = (float2) (l*cos(it*theta), l*sin(it*theta));
}

__kernel void next(
                __global float2* result,
                __global float2* mat,
                int matLen)
{
    int it = get_global_id(0);

    result[it] = mat[it];
}

__kernel void draw(
                __global float* result,
                __global float2* mat,
                int matLen,
                int width,
                int height)
{
    int it = get_global_id(0);
    
    float2 uv = (float2) (-0.5f + ((float) (it%width))/(width-1.f), 0.5f - ((float) ((it-(it%width)) / width))/(height-1.f));

    result[it] = 0.f;

    for(int i = 0; i < matLen; i++){
        if(length(mat[i].xy - uv.xy)<.01f){
            result[it] = 1.f;
        }
    }
}