import random,csv,pathlib
def solve(q):
    a=[int(c) if c!='.' else 0 for c in q]
    used=[0]*27
    units=[(i//9,9+i%9,18+i//27*3+i%9//3) for i in range(81)]
    for i,v in enumerate(a):
        if v:
            for u in units[i]:
                assert not used[u] & (1<<v)
                used[u]|=1<<v
    ans=[]
    def recurse():
        size=10
        for i,v in enumerate(a):
            if v:continue
            x,y,z=units[i]
            m=1022&~(used[x]|used[y]|used[z])
            if not m:return
            if m.bit_count()<size:
                best,mask,size=i,m,m.bit_count()
                if size==1:break
        if size==10:
            ans.append(''.join(map(str,a)))
            return
        while mask and len(ans)<2:
            b=mask&-mask
            mask-=b
            a[best]=b.bit_length()-1
            for u in units[best]:used[u]|=b
            recurse()
            for u in units[best]:used[u]^=b
            a[best]=0
    recurse()
    assert len(ans)==1
    return ans[0]
rows=list(csv.DictReader(open('custom.csv')))
assert len(rows)==2500 and len(set(r['question'] for r in rows))==2500
assert len(set(r['answer'] for r in rows))==500
used={r['question'] for file in ['exchange.csv','test250k.csv'] for r in csv.DictReader(open(file))}
for j,r in enumerate(rows):
    q=r['question']
    assert q not in used and solve(q)==r['answer']
    assert 81-q.count('.')==int(r['clues'])==45-5*(j%5)
    assert int(r['family'])==j//5
    if j%5:assert rows[j-1]['answer']==r['answer'] and all(b=='.' or a==b for a,b in zip(rows[j-1]['question'],q))
    used.add(q)
rng=random.Random(73)
with open('validation.csv','w') as f:
    w=csv.writer(f);w.writerow(['level','question','answer'])
    for level in ['easy','medium','hard','diabolical']:
        bank=pathlib.Path('exchange-bank/'+level+'.txt').read_text().splitlines()
        for line in rng.sample(bank,32):
            q=line.split()[1].replace('0','.')
            assert q not in used
            used.add(q)
            w.writerow([level,q,solve(q)])
print('Verified 2500 paired puzzles and 128 validation puzzles')
