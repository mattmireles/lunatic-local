#include <metal_stdlib>
using namespace metal;
#include "trits.h"
// One simdgroup per output row. Four lanes cooperate on a packed group,
// accumulating one or two output rows at a time. No activation quantization.
template<uint R, bool LUT>
inline void mv_impl(device const uchar *w,device const float *x,device float *y,
                    uint k,uint row,uint l) {
    uint p=l%4, nb=k/128;
    float val[R]={};
    for(uint b=l/4;b<nb;b+=8) {
        device const float *v=x+128*b;
        #pragma unroll
        for(uint r=0;r<R;++r) {
            device const uchar *u=w+((row+r)*nb+b)*28;
            uchar4 lo=*(device const uchar4*)(u+p*4);
            uchar2 hi=*(device const uchar2*)(u+16+p*2);
            uchar2 end=*(device const uchar2*)(u+24);
            ushort4 a=0;ushort2 h=0,q=0;
            if(LUT) {
                a=ushort4(T[lo.x],T[lo.y],T[lo.z],T[lo.w]);
                h=ushort2(T[hi.x],T[hi.y]);
                q=ushort2(T[end.x],T[end.y]);
            }
            float f=0;
            #pragma unroll
            for(ushort i=0;i<5;i++) {
                float4 d;float2 e;
                if(LUT) {
                    d=float4((a>>(2*i))&3)-1;
                    e=float2((h>>(2*i))&3)-1;
                } else {
                    d=float4((ushort4(lo)*3)>>8)-1;
                    e=float2((ushort2(hi)*3)>>8)-1;
                    lo*=3;hi*=3;
                }
                f+=dot(*(device const float4*)(v+16*i+4*p),d);
                f+=dot(*(device const float2*)(v+80+8*i+2*p),e);
            }
            float2 t=LUT?float2((q>>(2*p))&3)-1:
                float2((ushort2(uchar2(end*uchar4(1,3,9,27)[p]))*3)>>8)-1;
            f+=dot(*(device const float2*)(v+120+2*p),t);
            val[r]+=f*float(*(device const half*)(u+26));
        }
    }
    #pragma unroll
    for(uint i=0;i<R;i++){
        float s=simd_sum(val[i]);
        if(l==0)y[row+i]=s;
    }
}
#define MV(NAME,R,LUT) kernel void NAME(device const uchar *w [[buffer(0)]],device const float *x [[buffer(1)]],device float *y [[buffer(2)]],constant uint4 &dims [[buffer(3)]],uint g [[thread_position_in_grid]],uint l [[thread_index_in_simdgroup]]){mv_impl<R,LUT>(w,x,y,dims.x,(g/32)*R,l);}
MV(mv1,1,true)
MV(mv2,2,true)
MV(mv3,1,false)
MV(mv4,2,false)
// 256 threads per signed block. Grouped GDN channels are permuted on input.
kernel void fw(device const float *src [[buffer(0)]],device const float *signs [[buffer(1)]],
               device float *dst [[buffer(2)]], constant uint4 &dims [[buffer(3)]],
               uint2 g [[threadgroup_position_in_grid]],uint l [[thread_index_in_threadgroup]]) {
    threadgroup float sm[1024];
    uint base=g.x*1024, off=g.y*dims.x;
    #pragma unroll
    for(uint i=0;i<4;i++) {
        uint j=base+l+256*i,h=j/128;
        uint t=dims.w ? (h%3*16+h/3)*128+(j%128):j;
        float a=src[off+t]*signs[j];
        #pragma unroll
        for(uint b=1;b<32;b*=2) {
            float other=simd_shuffle_xor(a,ushort(b));
            a=(l&b)?other-a:a+other;
        }
        sm[l+256*i]=a;
    }
    #pragma unroll
    for(uint b=32;b<1024;b*=2){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for(uint i=0;i<2;i++){
            uint j=l+256*i;
            j+=j/b*b;
            float a=sm[j],o=sm[j+b];
            sm[j]=a+o;sm[j+b]=a-o;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=0;i<4;i++)dst[off+base+l+256*i]=sm[l+256*i]*(1.0f/32);
}
