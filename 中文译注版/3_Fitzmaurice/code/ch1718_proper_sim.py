"""18.2 节“恰当”插补的模拟：MAR 下用回归插补估计 Y2 的均值，比较三种做法的标准误与 95% 置信区间覆盖率。
在 3_Fitzmaurice 下运行：taskpolicy -b python3 code/ch1718_proper_sim.py（约 1 分钟），结果写入 code/ch1718_data/proper_mi_sim.json"""
import numpy as np
rng=np.random.default_rng(18); expit=lambda x:1/(1+np.exp(-x))
n,m,R=100,20,2000
res={k:[] for k in ['single','improper','proper']}
for r in range(R):
    y1=rng.normal(0,1,n); y2=1+0.6*y1+rng.normal(0,0.8,n)
    obs=rng.random(n)>expit(-0.5+1.0*y1)
    X=np.c_[np.ones(n),y1]; Xo=X[obs]; yo=y2[obs]; no=obs.sum()
    XtXi=np.linalg.inv(Xo.T@Xo); g=XtXi@Xo.T@yo; s2=np.sum((yo-Xo@g)**2)/(no-2)
    Xm=X[~obs]; nm=len(Xm)
    # single deterministic
    yc=y2.copy(); yc[~obs]=Xm@g; res['single'].append((yc.mean(), yc.std(ddof=1)/np.sqrt(n)))
    for kind in ['improper','proper']:
        est=[];w=[]
        for k in range(m):
            if kind=='proper':
                s2s=s2*(no-2)/rng.chisquare(no-2); gs=rng.multivariate_normal(g,s2s*XtXi)
            else: s2s,gs=s2,g
            yc=y2.copy(); yc[~obs]=Xm@gs+rng.normal(0,np.sqrt(s2s),nm)
            est.append(yc.mean()); w.append(yc.var(ddof=1)/n)
        est=np.array(est); W=np.mean(w); B=est.var(ddof=1); T=W+(1+1/m)*B
        res[kind].append((est.mean(), np.sqrt(T)))
out=[]
for k,v in res.items():
    v=np.array(v); cov=np.mean(np.abs(v[:,0]-1)<1.96*v[:,1])
    out.append((k,v[:,0].mean(),v[:,0].std(),v[:,1].mean(),cov)); print(k, 'mean %.3f sd %.4f meanSE %.4f cover %.3f'%out[-1][1:])
import json; json.dump(out,open('code/ch1718_data/proper_mi_sim.json','w'))
