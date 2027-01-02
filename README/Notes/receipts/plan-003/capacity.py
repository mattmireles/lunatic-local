"""Derive resource probes without changing either timed harness."""
from pathlib import Path
def swap(s,a,b):
    assert s.count(a)==1
    return s.replace(a,b)
p=Path("prism/series.cpp").read_text()
p=swap(p,"auto t0=Clock::now();","(void)ms;")
p=swap(p,"argc==4","argc==5")
p=swap(p,"c.n_ctx=262144;","c.n_ctx=std::stoi(argv[4]);")
p=swap(p,"llama_n_ctx(ctx)==262144","llama_n_ctx(ctx)==c.n_ctx")
p=p[:p.index('    printf("{\\"event\\":\\"loaded')] + '''
    feed(prompt.data(),512,0);
    feed(prompt.data()+512,1,512);
    printf("ctx %u, warm 513 tokens, top %d\\n",llama_n_ctx(ctx),top());
    std::this_thread::sleep_for(std::chrono::seconds(2));
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch(const exception &e) {
    fprintf(stderr,"cap: %s\\n",e.what());
    return 1;
}
'''
Path('prism/cap.cpp').write_text('#include <thread>\n'+p)
q=Path('qbench/crates/model/src/bin/p003v2.rs').read_text()
q=q[:q.index('    let ctx = if do_probe')] + '''
    let ctx = std::env::var("CAP")?.parse::<u32>()?;
''' + q[q.index('    ensure!(\n        !ids.is_empty()'):]
q=q[:q.index('        if do_probe || extend {')]+'''
        e.dec.reset_state(&gpu)?;
        let (logits,_)=e.pf.run_logits(&e.dec,&gpu,&g,&ids[..512],0)?;
        e.dec.step(&gpu,&g,argmax(&logits),512)?;
        println!("{}",json!({"capacity":ctx,"tokens":513,"hot":memory(),"after_load":after_load}));
        std::thread::sleep(std::time::Duration::from_secs(2));
    }
    Ok(())
}
'''
Path('qbench/crates/model/src/bin/cap.rs').write_text(q)
