"""没换过权重的账号，把自己的对局按同桌另外三家的平均实力（用全部对局、扣过运气量出来的）分成弱的一半和强的一半，各量一次；别的账号按换权重分段。
看实际差除以应有误差：1 就是没有多余的差别。分组：按自己的实力从强到弱。也打印全体的平均差。用法：run.sh 60_对手强弱.py"""
import json, os, sys, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.environ['P']); import 量 as Q
B,W=Q.B,os.environ['RL_W']; X=os.environ['D']+'/'
z=dict(np.load(W+'/指纹.npz')); g=(z['time']>='2026-12-02')&(z['time']<'2027-01-01'); tm,bot,rank=z['time'][g],z['ids'][g].astype(np.int64),z['rank'][g].astype(np.int64); day=np.array([t[:10] for t in tm]); dn=np.array([int(t[8:10]) for t in tm]); R=dict(np.load(W+'/运气_30天.npz')); use=R['ok']&~R['flag']; pos={(t,*b):i for i,t,b in zip(np.nonzero(use)[0],R['time'][use].tolist(),R['bot'][use].tolist())}; ix=np.array([pos.get((t,*b),-1) for t,b in zip(tm.tolist(),bot.tolist())]); has=ix>=0; L=np.zeros((len(tm),4,4)); L[has]=R['B1'][ix[has]]; u,J=np.unique(bot,return_inverse=True); J=J.reshape(-1,4); nb=len(u); order=np.argsort(rank,1); cut=json.load(open(X+'打法分段_前后合起来.json',encoding='utf8'))['分段']; ver=np.zeros_like(J); nv=np.ones(nb,int)
for a,v in cut.items():
    b=np.searchsorted(u,int(a))
    if b>=nb or u[b]!=int(a): continue
    k=0
    for s in v:
        m=(J==b)&((day>=s['起'])&(day<=s['止']))[:,None]
        if m.any(): ver[m]=k; k+=1
    nv[b]=max(k,1)
base,V,cnt=Q.fit(J,order,L,has,nb,True); opp=(base[J].sum(1,keepdims=True)-base[J])/3; fl=J.ravel(); st=np.r_[0,np.cumsum(cnt.astype(int))]; rg=np.random.default_rng(0)
def by(x):
    h=np.zeros(len(fl),np.int64); r=np.lexsort((rg.random(len(fl)),x.ravel(),fl))
    for b in range(nb): q=r[st[b]:st[b+1]]; h[q[len(q)//2:]]=1
    return h.reshape(-1,4)
late=np.repeat((dn>=17)[:,None],4,1); odd=np.repeat((dn%2==1)[:,None],4,1); S={'随便分':by(rg.random(J.shape)),'单日和双日':odd.astype(int),'前后半个月':late.astype(int),'对手弱的和强的':by(opp),'坐东南和西北':np.repeat(np.array([[0,0,1,1]]),len(J),0)}
def run(a):
    nm,mode,luck=a; h=S[nm]; c2=np.stack([np.bincount(fl,(h.ravel()==q),nb) for q in (0,1)]); test=(nv==1)&(c2.min(0)>=800); t=test[J]
    key=J*100+np.where(t,h,ver if mode=='别人按版本分段' else 0); uu,K=np.unique(key,return_inverse=True); K=K.reshape(-1,4); v,VV,c=Q.fit(K,order,L if luck else L*0,has if luck else has&False,len(uu),luck); T=np.nonzero(test)[0]; i0,i1=np.searchsorted(uu,T*100),np.searchsorted(uu,T*100+1); d=v[i1]-v[i0]; C=np.zeros((len(T),len(uu))); C[np.arange(len(T)),i1]=1; C[np.arange(len(T)),i0]=-1; M=np.eye(len(T))-1/len(T); d=M@d; VD=M@C@VV@C.T@M.T; s2=np.diag(VD); return nm,mode,luck,len(T),np.abs(d).mean()*B,np.sqrt((d**2).sum()/s2.sum()),np.sqrt(max((d**2).mean()-s2.mean(),0))*B,np.sqrt(s2.mean())*B
if __name__=='__main__':
    h=S['对手弱的和强的']; c2=np.stack([np.bincount(fl,(h.ravel()==q),nb) for q in (0,1)]); test=(nv==1)&(c2.min(0)>=800); t=test[J]; key=J*100+np.where(t,h,ver); uu,K=np.unique(key,return_inverse=True); K=K.reshape(-1,4); site=set(x['bot_id'] for x in json.load(open(X+'官网每日榜/2026-12-31.json',encoding='utf8'))['entries'])
    oh=np.array([[opp.ravel()[(fl==b)&(h.ravel()==q)].mean() for q in (0,1)] for b in np.nonzero(test)[0]])*B
    for nm,LL,hh in (('官网公式',L*0,has&False),('减运气',L,has)):
        v,VV,c=Q.fit(K,order,LL,hh,len(uu),nm!='官网公式'); T=np.nonzero(test)[0]; i0,i1=np.searchsorted(uu,T*100),np.searchsorted(uu,T*100+1); d=(v[i1]-v[i0])*B; se=np.sqrt(np.diag(VV)[i0]+np.diag(VV)[i1]-2*VV[i0,i1])*B; st=base[T]*B; o=np.argsort(-st); w=1/se**2
        print(nm,'全部',len(T),'个：打强对手比打弱对手，量出来平均高 %.1f ± %.1f 分'%((w@d)/w.sum(),1.96/w.sum()**.5),'；两半对手平均相差 %.0f 分'%(oh[:,1]-oh[:,0]).mean())
        for a,b in ((0,40),(40,80),(80,len(T)-20),(len(T)-20,len(T))): q=o[a:b]; x=d[q]-np.average(d[q],weights=w[q]); print('   第 %d–%d 强：平均高 %+.1f；实际差 ÷ 应有误差 %.2f'%(a+1,b,np.average(d[q],weights=w[q]),np.sqrt((x**2).sum()/(se[q]**2).sum()))) 
        q=np.argsort(-np.abs(d/se))[:5]; print('   差得最多：',[(int(u[T[k]]),'强弱 %.0f'%st[k],'%+.0f±%.0f'%(d[k],1.96*se[k])) for k in q])
