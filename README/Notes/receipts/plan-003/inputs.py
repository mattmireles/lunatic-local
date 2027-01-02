from meta import read
import hashlib,json,array
a,_=read('data/b.gguf')
tok={v:i for i,v in enumerate(a['tokenizer.ggml.tokens'])}
def encode(s):
 out=[]; s=s.replace(' ','Ġ').replace('\n','Ċ')
 i=0
 while i<len(s):
  for j in range(min(len(s),i+24),i,-1):
   if s[i:j] in tok:
    out.append(tok[s[i:j]]);i=j;break
  else:raise ValueError(s[i:i+4])
 return out
source=[]
for i in range(14000):
 source+=encode(f'def rule_{i}(items):\n    return [item for item in items if item % {i+2} == {i//2}]\n\n')
 if len(source)>=256000:break
ids=source[:256000]
assert len(ids)==256000
for n in [32000,64000,128000,256000]:
 end=encode('\n# Implement a Python function that merges two sorted lists in linear time.\ndef merge_sorted(left, right):\n')
 ids[n-len(end):n]=end
suffix=(encode('\n# Add unit tests for the edge cases, including duplicates and empty lists.\n')*8)[:64]
for name,row in [('prompt',ids),('suffix',suffix),('short',ids[:32000])]:
 arr=array.array('I',row).tobytes()
 open(name+'.u32','wb').write(arr);json.dump(row,open(name+'.json','w'))
 print(name,len(row),hashlib.sha256(arr).hexdigest())
