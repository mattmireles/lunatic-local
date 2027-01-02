def lookup(q):
    return sum((((q*3**i%256)*3)>>8) << (2*i) for i in range(5))
open('trits.h','w').write('constant ushort T[256]={'+','.join(str(lookup(q)) for q in range(256))+'};\n')
