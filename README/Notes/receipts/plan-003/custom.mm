#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cmath>
#include <cassert>
#include <vector>
#include <string>
#include <chrono>
#include <fstream>
using namespace std;
using Clock=chrono::steady_clock;
static void readfile(const char* path,void *ptr,size_t length,long offset=0){
    ifstream f(path,ios::binary);
    f.seekg(offset);
    assert(f.read((char*)ptr,length));
}
int main(int argc,char**argv){@autoreleasepool{
    // name file offset N K M input.f32 result.f32 [permute]
    assert(argc>=9);
    string name=argv[1];
    uint n=atoi(argv[4]),k=atoi(argv[5]),m=atoi(argv[6]);
    uint perm=argc==10?atoi(argv[9]):0;
    bool rot=name=="fw",pf=name.rfind("pf",0)==0;
    uint dims[4]={k,n,m,perm};
    size_t wb=rot?k*4:n*(k/128)*28,xb=m*k*4,yb=m*n*4;
    int copies=rot?128:min<size_t>(512,((256ull<<20)+wb-1)/wb);
    auto d=MTLCreateSystemDefaultDevice();auto q=[d newCommandQueue];NSError *err=nil;
    auto l=[d newLibraryWithURL:[NSURL fileURLWithPath:pf?@"prefill/pf_m2.metallib":@"decode.metallib"] error:&err];
    if(!l){NSLog(@"%@",err);return 2;}
    auto p=[d newComputePipelineStateWithFunction:[l newFunctionWithName:[NSString stringWithUTF8String:argv[1]]] error:&err];
    if(!p){NSLog(@"%@",err);return 3;}
    auto opts=MTLResourceStorageModeShared;
    auto x=[d newBufferWithLength:xb options:opts];
    auto w=[d newBufferWithLength:wb*copies options:opts];
    auto y=[d newBufferWithLength:yb*copies options:opts];
    assert(x && y && w);
    readfile(argv[2],w.contents,wb,atoll(argv[3]));
    for(int i=1;i<copies;i++)memcpy((char*)w.contents+i*wb,w.contents,wb);
    readfile(argv[7],x.contents,xb);
    if(pf)for(uint i=0;i<m*k;i++){float f=((float*)x.contents)[i];((_Float16*)x.contents)[i]=f;}
    memset(y.contents,255,yb*copies);
    MTLSize grid,threads;
    if(rot){assert(n==k);grid=MTLSizeMake(k/1024,m,1);threads=MTLSizeMake(256,1,1);}
    else if(pf){uint tile=name=="pf"?128:64;grid=MTLSizeMake(n/32,m/tile,1);threads=MTLSizeMake(tile,1,1);}
    else{uint R=(name=="mv2"||name=="mv4")?2:1;grid=MTLSizeMake(n/(4*R),1,1);threads=MTLSizeMake(128,1,1);}
    for(int rep=-2;rep<7;rep++){@autoreleasepool{
        auto t=Clock::now();
        auto cb=[q commandBuffer];auto e=[cb computeCommandEncoder];
        [e setComputePipelineState:p];
        [e setBytes:dims length:16 atIndex:3];
        [e setBuffer:rot?x:w offset:0 atIndex:0];[e setBuffer:rot?w:x offset:0 atIndex:1];
        [e setBuffer:y offset:0 atIndex:2];
        for(int j=0;j<copies;j++){
            if(!rot)[e setBufferOffset:j*wb atIndex:0];
            [e setBufferOffset:j*yb atIndex:2];
            [e dispatchThreadgroups:grid threadsPerThreadgroup:threads];
        }
        [e endEncoding];[cb commit];[cb waitUntilCompleted];
        assert(!cb.error);
        double wall=chrono::duration<double,micro>(Clock::now()-t).count()/copies;
        double gpu=1e6*(cb.GPUEndTime-cb.GPUStartTime)/copies;
        printf("{\"kernel\":\"%s\",\"n\":%u,\"k\":%u,\"m\":%u,\"perm\":%u,\"rep\":%d,\"copies\":%d,\"wall_us\":%.6f,\"gpu_us\":%.6f,\"max_threads\":%lu}\n",name.c_str(),n,k,m,perm,rep,copies,wall,gpu,p.maxTotalThreadsPerThreadgroup);
    }}
    float* out=(float*)y.contents;
    for(size_t i=0;i<yb/4;i++)assert(isfinite(out[i]));
    for(int i=1;i<copies;i++)assert(!memcmp(out,out+yb/4*i,yb));
    ofstream(argv[8],ios::binary).write((char*)out,yb);
}}
