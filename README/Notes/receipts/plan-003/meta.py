import struct,collections,json,sys,hashlib
def read(path):
 f=open(path,'rb')
 def rd(fmt):
  return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
 def s(): return f.read(rd('Q')).decode('utf-8','replace')
 def v(t):
  if t==8:return s()
  if t==9:
   tt=rd('I');return [v(tt) for i in range(rd('Q'))]
  return rd('BbHhIif?xxQqd'[t])
 assert f.read(4)==b'GGUF' and rd('I')==3
 nt=rd('Q');nm=rd('Q'); meta={}
 for _ in range(nm):
  k=s();meta[k]=v(rd('I'))
 tensors={}
 for _ in range(nt):
  k=s();shape=[rd('Q') for i in range(rd('I'))]; t=rd('I');o=rd('Q');tensors[k]=[t,shape,o]
 start=(f.tell()+31)//32*32
 for x in tensors.values():x[2]+=start
 return meta,tensors
if __name__=='__main__':
 for key in 'bq':
  a,t=read('data/'+key+'.gguf')
  print(key,len(t),{k:v for k,v in a.items() if k.startswith('qwen35.')},collections.Counter(v[0] for v in t.values()),list(t.items())[:4],list(t.items())[-3:])
  print(hashlib.sha256(str(a['tokenizer.ggml.tokens']).encode()).hexdigest())
  json.dump(t,open('evidence/'+key+'-tensors.json','w'))
