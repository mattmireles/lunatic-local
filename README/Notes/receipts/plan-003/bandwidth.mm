#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cassert>
int main(){@autoreleasepool{
 auto d=MTLCreateSystemDefaultDevice();auto q=[d newCommandQueue]; NSError *err=nil;
 NSString *source=@"#include <metal_stdlib>\nusing namespace metal;\nkernel void rd(device const uint4 *a [[buffer(0)]], device uint *b [[buffer(1)]], constant uint &n [[buffer(2)]],uint i [[thread_position_in_grid]], uint w [[threads_per_grid]]){uint4 z=0;for(uint j=i;j<n;j+=w)z+=a[j];uint v=simd_sum(z.x+z.y+z.z+z.w); if((i%32)==0)b[i/32]=v;}";
 auto l=[d newLibraryWithSource:source options:nil error:&err]; if(!l){NSLog(@"%@",err);return 1;}
 auto p=[d newComputePipelineStateWithFunction:[l newFunctionWithName:@"rd"] error:&err];assert(p);
 uint32_t size=1u<<30,n=size/16;
 auto a=[d newBufferWithLength:size options:MTLResourceStorageModeShared];
 auto b=[d newBufferWithLength:(1<<22) options:MTLResourceStorageModeShared];
 auto ptr=(uint32_t*)a.contents;
 uint32_t sum=0;
 for(uint32_t i=0;i<size/4;i++) {uint32_t x=i*2654435761u; x^=x>>16;ptr[i]=x;sum+=x;}
 for(int k=18;k<=23;k++) for(int rep=-2;rep<7;rep++){@autoreleasepool{
 auto cb=[q commandBuffer]; auto e=[cb computeCommandEncoder]; [e setComputePipelineState:p];
 [e setBuffer:a offset:0 atIndex:0];[e setBuffer:b offset:0 atIndex:1];[e setBytes:&n length:4 atIndex:2];
 [e dispatchThreads:MTLSizeMake(1<<k,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];[e endEncoding];
 [cb commit];[cb waitUntilCompleted];assert(!cb.error);
 uint32_t got=0;for(int j=0;j<(1<<k)/32;j++)got+=((uint32_t*)b.contents)[j];assert(got==sum);
 printf("{\"threads\":%d,\"rep\":%d,\"bytes\":%u,\"GBs\":%.4f}\n",1<<k,rep,size,size/(cb.GPUEndTime-cb.GPUStartTime)/1e9);
 }}
}}
