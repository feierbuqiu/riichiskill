"""“谁是最强”的把握为什么要把误差放大 1.3 倍：48 个虚拟联赛（照真实榜的散开程度，种子 90000–90047，和 52 号验收用的联赛不重），不分段、座位一起解。2027-01-01 19:28 的结果：
  排第一的那个账号，分数平均被高估 5.0 分（前十平均高估 0.8 分）：排到第一往往有一部分是碰巧。
  误差放大 1.00 倍：说最强 38%，真是 25%；对数得分 -2.481　　1.15 倍：34%、25%、-2.424　　1.30 倍：30%、25%、-2.411　　1.50 倍：26%、23%、-2.454
  取对数得分最好的 1.3。换一批新联赛验收见 52 号（说 33%，真是 41%，39 个联赛）。只用在“谁是最强”这一项，两两谁强、进前十、名次范围都不放大。
（定 1.3 的时候，量.py 的 read() 还没有自带这个放大；后来 read() 自带了，这里改为自己数，免得放大两次。）"""
import importlib, os, sys, time, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.environ['P']); sys.argv=['x','1','运气_30天.npz','B1']; C=importlib.import_module('52_把握老不老实'); Q=C.Q; B=Q.B; J,nb=C.J,C.nb
def lg(a):
    seed,th,al,I,w,gs,K=a; q,L=Q.play(J,th,al,seed,gs); t=(th-w@th)[I]; e,V,c=Q.fit(J,q,L,~C.nh,nb,seat=True); e=e[I]; T=Q.post(e,V[np.ix_(I,I)],3000,500,K=K,seed=seed); m=T.mean(0); o=np.argsort(-m); rt=np.argsort(np.argsort(-t))+1; r=dict(b1=(m-t)[o[0]]*B,b10=(m-t)[o[:10]].mean()*B,b30=(m-t)[o[:30]].mean()*B,raw10=(e-t)[np.argsort(-e)[:10]].mean()*B)
    for f in (1,1.15,1.3,1.5): X=m+f*(T-m); R=Q.read(X); p=np.bincount(X.argmax(1),minlength=X.shape[1])/len(X); oo=np.argsort(-p); k=int(np.searchsorted(p[oo].cumsum(),.95))+1; r[f]=(p.max(),oo[0]==t.argmax(),np.log(max(p[t.argmax()],1e-4)),k,t.argmax() in oo[:k],((t>=R['lo'])&(t<=R['hi'])).mean(),((t>=R['lo'])&(t<=R['hi']))[rt<=30].mean(),R['top10'][o[:20]].sum(),(rt<=10)[o[:20]].sum())
    return r
if __name__=='__main__':
    t0=time.time(); Z=C.Z; m=C.m; L0=Z['B1'][m].astype(float); v,V,c,gs,_=Q.fit(J,C.order,L0,np.ones(len(J),bool),nb,seat=True,full=True); I=np.nonzero(c>=2000)[0]; w=c/c.sum(); al=Q.alpha(.507,J); T=Q.post(v[I],V[np.ix_(I,I)],4000,800,seed=9); base=np.where(c<300,np.median(v),v); N=48
    for K in (6,3):
        jobs=[]
        for s in range(N): th=base.copy(); th[I]=T[s*4000//N]; jobs.append((90000+s,th,al,I,w,gs,K))
        with Pool(12) as p: R=p.map(lg,jobs,chunksize=1)
        g=lambda k: np.mean([r[k] for r in R]); print('K=%d　估计减真值（分）：排第一的 %+.1f，前十 %+.1f，前三十 %+.1f；不收缩的前十 %+.1f'%(K,g('b1'),g('b10'),g('b30'),g('raw10')))
        for f in (1,1.15,1.3,1.5): a=np.array([r[f] for r in R],float).mean(0); print('   误差放大 %.2f 倍：说最强 %.0f%%，真是 %.0f%%；对数得分 %.3f；圈 %.0f 个圈中 %.0f%%；95%% 范围盖住 %.1f%%，前 30 名 %.1f%%；前二十名里说有 %.1f 个真前十，实有 %.1f'%(f,100*a[0],100*a[1],a[2],a[3],100*a[4],100*a[5],100*a[6],a[7],a[8]))
    print(round(time.time()-t0),'秒')
