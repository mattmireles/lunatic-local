// Replay one real PTQ1_0 matrix from GGUF against already rotated activations.
// Repetitions time synchronous ggml graph calls, excluding copies and readback.
// Each graph holds distinct, byte-identical matrix buffers to dilute cache reuse.
// GGML can overlap independent projections. These times are throughput proxies.
#include "ggml.h"
#include "ggml-metal.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>
#include <string>
#include <stdexcept>
#include <limits>

using namespace std;
static void check(bool ok, const char *what) {
    if (!ok) throw runtime_error(what);
}

int main(int argc, char **argv) try {
    check(argc>=8 && argc<=11, "project GGUF ABS_OFFSET N K M INPUT.f32 OUTPUT.f32 [REPS=7] [COPIES=0/auto] [WARMUPS=2]");
    const auto offset = stoll(argv[2]);
    const auto n = stoll(argv[3]), k = stoll(argv[4]), m = stoll(argv[5]);
    check(offset>=0 && n>0 && n<=262144 && k>0 && k<=32768 && k%128==0 && (m==1 || m==128),"invalid shape");
    const size_t wb = n*(k/128)*28, xb = m*k*4, yb = m*n*4;
    const int reps = argc>=9 ? stoi(argv[8]) : 7;
    int copies = argc>=10 ? stoi(argv[9]) : 0;
    const int warm = argc>=11 ? stoi(argv[10]) : 2;
    const size_t target = 256ull<<20;
    if (!copies) copies = int(min<size_t>(512,(target+wb-1)/wb));
    check(reps>=1 && reps<=10000 && copies>=1 && copies<=512 && warm>=0 && warm<=1000, "invalid repeat arguments");
    check((wb+yb)*copies+xb<=4ull*1024*1024*1024, "graph above 4 GiB");
    ifstream weights(argv[1],ios::binary), input(argv[6],ios::binary);
    check(weights.good() && input.good(),"opening weights or input");
    vector<char> packed(wb);
    vector<float> activations(xb/sizeof(float)), output(yb/sizeof(float));
    weights.seekg(offset);
    check(bool(weights.read(packed.data(),wb)), "reading packed weight bytes");
    check(bool(input.read(reinterpret_cast<char *>(activations.data()),xb)) && input.peek()==EOF, "wrong input size");
    for(auto x:activations) check(isfinite(x),"nonfinite input");
    const auto backend = ggml_backend_metal_init();
    check(backend && ggml_backend_is_metal(backend),"initializing ggml Metal");
    const size_t cap = 2*copies+64;
    ggml_context *ctx = ggml_init({ggml_graph_overhead_custom(cap,false)+cap*ggml_tensor_overhead()+65536, nullptr, true});
    check(ctx!=nullptr,"allocating graph metadata");
    auto graph = ggml_new_graph_custom(ctx,cap,false);
    ggml_tensor *x = ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,m);
    ggml_set_input(x);
    vector<ggml_tensor*> w(copies),y(copies);
    for(int i=0;i<copies;++i) {
        w[i] = ggml_new_tensor_2d(ctx,GGML_TYPE_PTQ1_0,k,n);
        y[i] = ggml_mul_mat(ctx,w[i],x);
        check(ggml_nbytes(w[i])==wb && ggml_nbytes(y[i])==yb && ggml_nbytes(x)==xb, "GGML byte count");
        ggml_set_output(y[i]);
        ggml_build_forward_expand(graph,y[i]);
    }
    check(ggml_graph_n_nodes(graph)==copies, "projection count");
    auto buf=ggml_backend_alloc_ctx_tensors(ctx,backend);
    check(buf && ggml_backend_supports_op(backend,y[0]), "unsupported native Metal projection or allocation failed");
    ggml_backend_tensor_set(x,activations.data(),0,xb);
    vector<float> blank(yb/4,numeric_limits<float>::quiet_NaN());
    for(int i=0;i<copies;++i) {
        ggml_backend_tensor_set(w[i],packed.data(),0,wb);
        ggml_backend_tensor_set(y[i],blank.data(),0,yb);
    }
    ggml_backend_synchronize(backend);
    vector<double> us;
    for(int i=-warm;i<reps;i++) {
        auto start=chrono::steady_clock::now();
        auto status=ggml_backend_graph_compute(backend,graph);
        auto end=chrono::steady_clock::now();
        check(status==GGML_STATUS_SUCCESS,"graph computation failed");
        if(i>=0) us.push_back(chrono::duration<double,micro>(end-start).count()/copies);
    }
    for(int i=0;i<copies;++i) {
        ggml_backend_tensor_get(y[i],output.data(),0,yb);
        for(auto z:output) check(isfinite(z),"nonfinite output");
        if(i==0) blank=output;
        else check(blank==output,"repeat buffers not identical");
    }
    ofstream out(argv[7],ios::binary);
    out.write(reinterpret_cast<const char *>(output.data()),yb);
    out.close();
    check(bool(out),"writing output");
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    printf("{\"k\":%lld,\"m\":%lld,\"n\":%lld,\"copies\":%d,\"reps\":%d,\"warmups\":%d,\"weight_bytes\":%zu,\"us\":[",k,m,n,copies,reps,warm,wb);
    for(size_t i=0;i<us.size();++i) printf("%s%.9f",i?",":"",us[i]);
    sort(us.begin(),us.end());
    double med=0.5*(us[reps/2]+us[(reps-1)/2]);
    printf("],\"median_us\":%.9f,\"gbps\":%.6f,\"timer\":\"synchronous_ggml_wall\",\"weight_set_bytes\":%zu}\n",med,wb/(med*1000.),wb*copies);
    return 0;
} catch(const std::exception &e) {
    fprintf(stderr,"project: %s\n",e.what());
    return 1;
}
