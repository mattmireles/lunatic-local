// Cumulative prefill series on nested prefixes using Prism llama.cpp.
// Every boundary saves recurrent state only, then trims appended KV rows
// after restoring the recurrent state. No generated IDs enter later prefixes.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>
#include <stdexcept>
using namespace std;
using Clock=chrono::steady_clock;
static double ms(Clock::time_point t) {return chrono::duration<double,milli>(Clock::now()-t).count();}
static void check(bool v,const char *why) { if(!v) throw runtime_error(why); }
static vector<llama_token> ids(const char *path,int n,int vocab) {
    ifstream f(path,ios::binary);
    vector<llama_token> v(n);
    check(f.read((char*)v.data(),4*n) && f.peek()==EOF,"expected fixed-length raw .u32 file");
    for(auto id:v) check(id>=0 && id<vocab,"bad token");
    return v;
}
int main(int argc,char **argv) try {
    setvbuf(stdout,nullptr,_IOLBF,0);
    check(argc==4,"series model.gguf prompt.u32 suffix.u32");
    auto t0=Clock::now();
    llama_backend_init();
    auto p=llama_model_default_params();
    p.n_gpu_layers=999;
    p.use_extra_bufts=false;
    auto model=llama_model_load_from_file(argv[1],p);
    check(model,"model load");
    int nv=llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto prompt=ids(argv[2],256000,nv), suffix=ids(argv[3],64,nv);
    auto c=llama_context_default_params();
    c.n_ctx=262144; c.n_batch=2048; c.n_ubatch=512; c.n_seq_max=1;
    c.type_k=c.type_v=GGML_TYPE_F16; c.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    c.offload_kqv=true; c.no_perf=false;
    auto ctx=llama_init_from_model(model,c);
    check(ctx && llama_n_ctx(ctx)==262144,"context creation");
    auto batch=llama_batch_ext_init(ctx);
    check(batch,"batch");
    auto mem=llama_get_memory(ctx);
    auto feed=[&](const llama_token *x,int n,int pos) {
        llama_batch_ext_clear(batch);
        for(int i=0;i<n;i++) {
            int idx=llama_batch_ext_add_token(batch,0,x[i]);
            llama_pos v=pos+i;
            check(idx==i && llama_batch_ext_set_pos(batch,idx,&v),"bad batch");
        }
        check(llama_batch_ext_set_output_logits(batch,n-1,true),"logits flag");
        check(!llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch),"decode failed");
        llama_synchronize(ctx);
    };
    auto top=[&]() -> llama_token {
        float *x=llama_get_logits_ith(ctx,-1);
        check(x,"no logits");
        auto best=max_element(x,x+nv);
        check(isfinite(*best),"nonfinite top");
        return best-x;
    };
    // Warm prefill and single-token dispatch. Clear all state before measurement.
    feed(prompt.data(),512,0);
    feed(prompt.data()+512,1,512);
    llama_memory_clear(mem,true);
    llama_synchronize(ctx);
    check(llama_memory_seq_pos_max(mem,0)<0,"nonempty warmup state");
    printf("{\"event\":\"loaded\",\"ctx\":262144,\"batch\":2048,\"ubatch\":512,\"load_warm_ms\":%.4f}\n",ms(t0));
    double cum=0;
    int pos=0;
    constexpr auto flags=LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
    for(int end:{32000,64000,128000,256000}) {
        int start=pos;
        double stage=0;
        while(pos<end) {
            int n=min(2048,end-pos);
            auto t=Clock::now();
            feed(prompt.data()+pos,n,pos);
            double dt=ms(t);
            pos+=n;
            stage+=dt;
            fprintf(stderr,"prefill %d/%d %.1f tok/s\n",pos,end,1000*n/dt);
            printf("{\"event\":\"chunk\",\"pos\":%d,\"n\":%d,\"ms\":%.6f}\n",pos,n,dt);
        }
        cum+=stage;
        auto ts=Clock::now();
        llama_token first=top();
        double sample=ms(ts);
        check(llama_memory_seq_pos_max(mem,0)==pos-1,"incorrect prefill length");
        vector<uint8_t> state(llama_state_seq_get_size_ext(ctx,0,flags));
        check(!state.empty() && state.size()<(1ull<<30),"invalid checkpoint size");
        check(llama_state_seq_get_data_ext(ctx,state.data(),state.size(),0,flags)==state.size(),"save failed");
        printf("{\"event\":\"prefill\",\"ctx\":%d,\"start\":%d,\"stage_ms\":%.6f,\"cumulative_ms\":%.6f,\"stage_tps\":%.4f,\"pp_tps\":%.4f,\"first_id\":%d,\"sample_ms\":%.6f,\"checkpoint_bytes\":%zu}\n",pos,start,stage,cum,(end-start)*1e3/stage,end*1e3/cum,first,sample,state.size());
        int cur=pos;
        auto generate=[&](llama_token id,const char *label,double ttft) {
            llama_token y[64]={id};
            double step[63];
            auto t=Clock::now();
            for(int i=1;i<64;i++) {
                auto tick=Clock::now();
                feed(y+i-1,1,cur++);
                y[i]=top();
                step[i-1]=ms(tick);
            }
            double dt=ms(t);
            printf("{\"event\":\"%s\",\"ctx\":%d,\"prefix\":%d,\"ttft_ms\":%.6f,\"decode_ms\":%.6f,\"tps\":%.6f,\"ids\":[",label,end,cur-63,ttft,dt,63000./dt);
            for(int i=0;i<64;i++) printf("%s%d",i?",":"",y[i]);
            printf("],\"step_ms\":[");
            for(int i=0;i<63;i++) printf("%s%.6f",i?",":"",step[i]);
            printf("]}\n");
            return y[63];
        };
        auto pending=generate(first,"decode",cum+sample);
        vector<llama_token> tail={pending};
        tail.insert(tail.end(),suffix.begin(),suffix.end());
        auto t=Clock::now();
        feed(tail.data(),65,cur); cur+=65;
        auto next=top();
        generate(next,"cached",ms(t));
        check(llama_state_seq_set_data_ext(ctx,state.data(),state.size(),0,flags)==state.size(),"restore failed");
        check(llama_memory_seq_rm(mem,0,end,-1),"KV trim failed");
        llama_synchronize(ctx);
        check(llama_memory_seq_pos_max(mem,0)==end-1,"post-trim position");
        printf("{\"event\":\"restored\",\"ctx\":%d}\n",end);
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch(const exception &e) {
    fprintf(stderr,"series: %s\n",e.what());
    return 1;
}
