import os,subprocess,concurrent.futures,hashlib,time
def fetch(key):
 repo,rev,fname,size,sha={
 'b':('prism-ml/Ternary-Bonsai-2.5-27B-GGUF','28a7093cc25bc151cc2b284c5570f12ce343fdcf','Ternary-Bonsai-2.5-27B-PTQ1_0.gguf',5993834848,'929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe'),
 'q':('lmstudio-community/Qwen3.8-27B-GGUF','5a7da681f60570ab5b439a587e912d2e5eddb582','Qwen3.8-27B-Q4_K_M.gguf',16810714336,'e00082f779fa385cee8c68a3ec8833a75778cc87272240b942f74e0b8243e520')}[key]
 url=f'https://huggingface.co/{repo}/resolve/{rev}/{fname}'
 dest=f'data/{key}.gguf'
 step=64*1024**2
 fd=os.open(dest,os.O_CREAT|os.O_RDWR,0o644)
 start=time.time()
 def chunk(i):
  e=min(size,i+step)
  for j in range(5):
   b=subprocess.run(['curl','-fsSL','--max-time','120','--max-filesize',str(e-i),'--range',f'{i}-{e-1}',url],stdout=subprocess.PIPE).stdout
   if len(b)==e-i:break
   time.sleep(2+j)
  assert len(b)==e-i
  assert os.pwrite(fd,b,i)==len(b)
  print(key,i,e,round(time.time()-start,1),flush=True)
 with concurrent.futures.ThreadPoolExecutor(5 if key=='q' else 4) as pool:list(pool.map(chunk,range(0,size,step)))
 os.close(fd)
 h=hashlib.sha256()
 with open(dest,'rb') as inp:
  for block in iter(lambda:inp.read(4*1024**2),b''):h.update(block)
 print(key,h.hexdigest(),h.hexdigest()==sha,flush=True); assert h.hexdigest()==sha
with concurrent.futures.ThreadPoolExecutor(2) as pool:list(pool.map(fetch,'bq'))
