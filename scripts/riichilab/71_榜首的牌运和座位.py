"""28天榜首：评分降低的部分里，座位占几分"""
import importlib.util, glob, json, os, sys, datetime as dt, numpy as np
from multiprocessing import Pool
H=os.environ['P']; sys.path.insert(0,H); import 量 as Q
p=importlib.util.spec_from_file_location('m59',H+'/59_历任榜首_当天.py'); M=importlib.util.module_from_spec(p); p.loader.exec_module(M); B=Q.B
def one(f):
    e=json.load(open(f,encoding='utf8')); d1=e['date']; d0=(dt.date.fromisoformat(d1)-dt.timedelta(29)).isoformat(); m=(M.day>=d0)&(M.day<=d1); top=min(e['entries'],key=lambda x:x['rank'])['bot_id']; u,J=np.unique(M.bot[m],return_inverse=True); J=J.reshape(-1,4); o=np.argsort(M.rank[m],1); l,h=M.L[m],M.has[m]; JV,own=Q.versions(u,J,M.day[m]); k=len(own); i=int(np.nonzero(u==top)[0][0]); c=np.bincount(J.ravel(),minlength=len(u)); acc=lambda r: (np.bincount(own,r[0]*r[2],len(u))/c)[i]*B
    a=acc(Q.fit(JV,o,l*0,h&False,k)); b=acc(Q.fit(JV,o,l,h,k)); t=acc(Q.fit(JV,o,l,h,k,True)); return d1[5:],top,round(a-t,2),round(a-b,2),round(b-t,2)
if __name__=='__main__':
    M.luck(); F=sorted(glob.glob(M.X+'官网每日榜/2026-*.json'))
    with Pool(8) as P: R=P.map(one,F,chunksize=1)
    print('日期 榜首 合计 牌运 座位'); [print(*r) for r in R]; x=np.array([r[2:] for r in R]); print('平均',x.mean(0).round(2),'座位绝对值最大',np.abs(x[:,2]).max()); json.dump([dict(date=r[0],bot_id=r[1],luck_and_seats=r[2],luck_only=r[3],seats=r[4]) for r in R],open(os.environ['D']+'/论文/数据/leaders_luck_and_seats.json','w'),indent=1)
