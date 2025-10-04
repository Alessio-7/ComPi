#define pi 3.14f
#define dt 0.03f
#define g 9.8f
#define l 1.f
#define m 1.f

__kernel void initial(
                __global float4* result,
                int width,
                int height)
{
	int it = get_global_id(0);
    float2 uv = (float2) (-0.5 + ((float) (it%width))/(width-1.), 0.5 - ((float) ((it-(it%width)) / width))/(height-1.));
    //float2 uv = (float2) (((float) (it%width))/(width-1.), ((float) ((it-(it%width)) / width))/(height-1.));

    result[it] = (float4)(uv*(2.f*pi), 0., 0.);
}

__kernel void next(
                __global float4* result,
                __global float4* mat,
                int matLen)
{
    int it = get_global_id(0);

    #define v mat[it]

    float c = cos(v.x-v.y);
    float s = sin(v.x-v.y);
    float den = 2. - c*c;

    float a = g*l*sin(v.x);
    float b = g*l*sin(v.y);

    float2 a_ = (float2)((c*b-2.*a-s*(c*v.z*v.z+v.w*v.w))/den, (2.*a*c-2.*b+s*(c*v.w*v.w+v.z*v.z))/den);
    
    v.zw += a_*dt;
    v.xy += v.zw*dt;

    result[it] = v;
}

__kernel void draw(
                __global float* result,
                __global float4* mat,
                int matLen,
                int width,
                int height
                )
{
    int it = get_global_id(0);
    //result[it] = pi*10.*(0.7+0.3*sin((mat[it].x + mat[it].y)/20.));
    result[it] = mat[it].x + mat[it].y;
}