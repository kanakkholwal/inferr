import struct, sys
sys.stdout.reconfigure(encoding='utf-8')
from collections import Counter
T = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def rd(f, fmt): return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))[0]
def rstr(f): return f.read(rd(f,'Q')).decode('utf-8','replace')
def rval(f, t):
    if t == 8: return rstr(f)
    if t == 9:
        et, n = rd(f,'I'), rd(f,'Q')
        vals = [rval(f, et) for _ in range(n)]
        return vals if n <= 32 else f'[{n} x type{et}] first={vals[:4]}'
    return rd(f, T[t])
with open(sys.argv[1],'rb') as f:
    assert f.read(4) == b'GGUF'
    ver, nt, nkv = rd(f,'I'), rd(f,'Q'), rd(f,'Q')
    print('version', ver, 'tensors', nt)
    for _ in range(nkv):
        k = rstr(f); v = rval(f, rd(f,'I'))
        print(f'{k} = {str(v)[:400]}')
    types = Counter(); shown = 0
    for _ in range(nt):
        name = rstr(f); nd = rd(f,'I'); dims = [rd(f,'Q') for _ in range(nd)]; ty = rd(f,'I'); off = rd(f,'Q')
        types[ty] += 1
        if name.startswith('blk.0.') or name.startswith('blk.1.') or not name.startswith('blk.') or (len(sys.argv)>2 and sys.argv[2] in name):
            print(f'  {name} {dims} type={ty}')
    print('tensor types', dict(types))
