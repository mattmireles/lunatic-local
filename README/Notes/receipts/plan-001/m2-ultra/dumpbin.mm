// Dump the AGX machine code Metal compiles for one kernel: builds the library from source text,
// makes a compute pipeline, stores it in an MTLBinaryArchive and writes the archive to a file.
// Args: SOURCE.metal OUT.bin [FUNCTION=kq2]
#import <Metal/Metal.h>
#include <cstdio>
int main(int argc, char** argv) {
  @autoreleasepool {
    if (argc < 3) { fprintf(stderr, "usage: dumpbin SRC OUT [FN]\n"); return 2; }
    NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]] encoding:NSUTF8StringEncoding error:nil];
    NSString* fn = argc > 3 ? [NSString stringWithUTF8String:argv[3]] : @"kq2";
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
    if (!lib) { fprintf(stderr, "compile: %.600s\n", err.description.UTF8String); return 1; }
    id<MTLFunction> f = [lib newFunctionWithName:fn];
    if (!f) { fprintf(stderr, "no function\n"); return 1; }
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f options:0 reflection:nil error:&err];
    if (!p) { fprintf(stderr, "pipeline: %s\n", err.description.UTF8String); return 1; }
    MTLBinaryArchiveDescriptor* ad = [[MTLBinaryArchiveDescriptor alloc] init];
    id<MTLBinaryArchive> ar = [dev newBinaryArchiveWithDescriptor:ad error:&err];
    MTLComputePipelineDescriptor* pd = [[MTLComputePipelineDescriptor alloc] init];
    pd.computeFunction = f;
    if (![ar addComputePipelineFunctionsWithDescriptor:pd error:&err]) { fprintf(stderr, "add: %s\n", err.description.UTF8String); return 1; }
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[2]]];
    if (![ar serializeToURL:url error:&err]) { fprintf(stderr, "serialize: %s\n", err.description.UTF8String); return 1; }
    printf("%s %s: maxThreads/TG %lu, tgMem %lu, kernelMem %lu\n", dev.name.UTF8String, fn.UTF8String,
           (unsigned long)p.maxTotalThreadsPerThreadgroup, (unsigned long)p.staticThreadgroupMemoryLength, (unsigned long)p.staticThreadgroupMemoryLength);
  }
  return 0;
}
