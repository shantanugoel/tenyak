"""Marginal per-kernel cost per decode step from an nsys sqlite export.

    python3 tools/prof/marg.py tmp/prof/NAME.sqlite [TOP]

Splits the trace into steps at >0.4 ms gaps, takes the last four full steps,
and charges each kernel only the time it extends the step (overlap under PDL
is not double-counted).
"""
import sqlite3,collections,sys
db=sqlite3.connect(sys.argv[1])
rows=db.execute("select k.start,k.end,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id order by k.start").fetchall()
steps=[];cur=[rows[0]]
for r in rows[1:]:
    if r[0]-cur[-1][1]>0.4e6: steps.append(cur);cur=[r]
    else: cur.append(r)
steps.append(cur)
big=max(len(s) for s in steps[-6:])
S=[s for s in steps if len(s)==big][-4:]
agg=collections.defaultdict(float); cnt=collections.defaultdict(int)
for s in S:
    pe=s[0][0]
    for a,b,n in s:
        agg[n]+=max(0,b-pe)/1e6/len(S); cnt[n]+=1; pe=max(pe,b)
tot=sum(agg.values()); print('span/step %.2f ms, kernels %d'%(tot,big))
for n,v in sorted(agg.items(),key=lambda x:-x[1])[:int(sys.argv[2]) if len(sys.argv)>2 else 30]: print('%8.3f ms %5d  %s'%(v,cnt[n]//len(S),n))
