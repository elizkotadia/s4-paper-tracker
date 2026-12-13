
import pandas as pd, numpy as np, json, sys, math
from collections import defaultdict
B='/workspace/nse-search/'
OUT=B+'r40/'
parts=['eq_part0','eq_part1','eq_part2','eq_part3','eq_part4a','eq_part5b']
eq=pd.concat([pd.read_parquet(B+'r33/xfer/%s.parquet'%p) for p in parts])
eq['sym']=eq['sym'].astype(str); eq['date']=pd.to_datetime(eq['date'])
eq=eq.drop_duplicates(['sym','date'],keep='last')
etf=set(pd.read_csv(B+'r37/etf_syms.csv').iloc[:,0].astype(str))
eq=eq[~eq.sym.isin(etf)]
O=eq.pivot(index='date',columns='sym',values='aopen').astype('float64')
C=eq.pivot(index='date',columns='sym',values='aclose').astype('float64')
V=eq.pivot(index='date',columns='sym',values='val').astype('float64')
dates=C.index
g=pd.read_parquet(B+'r38/goldbees_daily_box.parquet'); g['date']=pd.to_datetime(g['date']); g=g.set_index('date').reindex(dates).ffill()
gi=g.index.get_loc(pd.Timestamp('2019-12-19'))
if g['aopen'].iloc[gi] < 0.95*g['aclose'].iloc[gi-1]: g.iloc[gi,g.columns.get_loc('aopen')]=g['aclose'].iloc[gi-1]
assert g['aclose'].pct_change().abs().max()<0.15
Cf=C.ffill()
mv126=V.rolling(126,min_periods=100).mean()
r=Cf.pct_change(fill_method=None)
bad=(r.abs()>0.4)
rc=r.where(~bad,0.0).fillna(0)
F=((1+rc)/(1+r.fillna(0))).cumprod()
CC=(Cf*F); OC=(O*F)
OCf=OC.fillna(CC.shift(1))
CCv=CC.values; OCv=OCf.values; syms=list(C.columns); sidx={s:k for k,s in enumerate(syms)}
std252=r.rolling(252,min_periods=200).std()
ms=pd.Series(dates,index=dates); me=ms.groupby([dates.year,dates.month]).max().values
me=[d for d in me if d>=pd.Timestamp('2014-12-01')]
def ranks(i,kind):
    ok=C.iloc[i].notna() & O.iloc[i+1].notna() & mv126.iloc[i].notna()
    u=mv126.iloc[i][ok].nlargest(200).index
    if kind=='M0': sc=C.iloc[i][u]/Cf.iloc[i-252][u]-1
    else: sc=(Cf.iloc[i-21][u]/Cf.iloc[i-252][u]-1)/(std252.iloc[i][u]*np.sqrt(252))
    sc=sc.dropna(); df=pd.DataFrame({'s':sc.index,'v':sc.values}).sort_values(['v','s'],ascending=[False,True])
    return list(df.s)
RK={}
for kind in ['M0','M2']:
    RK[kind]={}
    for d in me:
        i=dates.get_loc(d)
        if i+1<len(dates): RK[kind][i+1]=(ranks(i,kind),pd.Timestamp(d).month)
TXN=0.0000297;SEBI=0.000001;GST=0.18*(TXN+SEBI)
BR=0.001+0.00015+TXN+SEBI+GST; SR=0.001+TXN+SEBI+GST; DP=15.93
dv=pd.read_csv(B+'r37/trades_D1_50L.csv'); dv['entry_date']=pd.to_datetime(dv.entry_date); dv['exit_date']=pd.to_datetime(dv.exit_date)
ENT={}
for _,row in dv.iterrows(): ENT.setdefault(row.entry_date,[]).append((row.sym,float(row.avg20_val_t6),row.exit_date))
VAR={'S0':('M2',20,20,'M',True),'S1':('M2',10,10,'M',False),'S2':('M2',10,20,'M',False),'S3':('M2',8,16,'M',False),'S4':('M0',10,20,'M',False),'S5':('M2',10,10,'Q',False)}
def FY(d): return d.year+1 if d.month>=4 else d.year
def run(var,nav0,slipm=1.0,goldover=None,tax=False,trace=False):
    kind,N,K,freq,full=VAR[var]; wm=0.65
    sm=0.0015*slipm; sd=0.003*slipm
    gO=g['aopen'].values.copy(); gC=g['aclose'].values.copy()
    if goldover is not None:
        s0=int(np.searchsorted(dates.values,np.datetime64('2025-01-01'))); base=gC[s0-1]; dd=(1+goldover)**(1/252)
        for j in range(s0,len(dates)): gO[j]=base*dd**(j-s0); gC[j]=base*dd**(j-s0+1)
    pk={j:v[0] for j,v in RK[kind].items() if freq=='M' or v[1] in (12,3,6,9)}
    start=min(RK[kind]); cash=float(nav0)
    mom={}; gold=0; div={}
    lots=defaultdict(list)  # key -> [units, date, basis/unit]
    fyb=defaultdict(lambda: {'st':0.0,'lt':0.0,'gst':0.0,'glt':0.0,'int':0.0})
    cf={'st':0.0,'lt':0.0,'gst':0.0,'glt':0.0}; taxpaid={}
    D=defaultdict(float); D['dpy']=defaultdict(float); D['cy']=defaultdict(float)
    cnt=defaultdict(int); navs=[]
    def buy(key,u,p,slip,d):
        nonlocal cash
        v=u*p; c=v*(BR+slip); cash-=v+c; lots[key].append([u,d,(v+c)/u])
        D['cost']+=c; D['cy'][d.year]+=c
    def sell(key,u,p,slip,d):
        nonlocal cash
        v=u*p; c=v*(SR+slip)+DP; cash+=v-c; D['cost']+=c; D['dp']+=DP; D['cy'][d.year]+=c; D['dpy'][d.year]+=DP; cnt['sells']+=1
        pr=(v-c)/u; rem=u; f=FY(d); isg=key[0]=='g'
        while rem>0:
            L=lots[key][0]; q=min(rem,L[0]); gain=q*(pr-L[2]); lt=(d-L[1]).days>365
            fyb[f][('g' if isg else '')+('lt' if lt else 'st')]+=gain
            L[0]-=q; rem-=q
            if L[0]==0: lots[key].pop(0)
        if not lots[key]: lots.pop(key)
    def settle(f):
        x=fyb[f]
        st=x['st']+cf['st']; lt=x['lt']+cf['lt']
        if st<0 and lt>0: z=min(-st,lt); st+=z; lt-=z
        cf['st']=min(st,0.0); cf['lt']=min(lt,0.0)
        t=0.20*max(st,0)+0.125*max(max(lt,0)-125000,0)
        gs=x['gst']+cf['gst']; gl=x['glt']+cf['glt']
        if gs<0 and gl>0: z=min(-gs,gl); gs+=z; gl-=z
        cf['gst']=min(gs,0.0); cf['glt']=min(gl,0.0)
        t+=0.30*max(gs,0)+0.125*max(gl,0)+0.30*x['int']
        taxpaid[f]=t; return t
    lastfy=FY(dates[start]); trc=[]
    for j in range(start,len(dates)):
        d=dates[j]
        if j>start and cash>0:
            it=cash*(1.06**(1/252)-1); cash+=it; fyb[FY(d)]['int']+=it
        if FY(d)!=lastfy:
            t=settle(lastfy)
            if tax: cash-=t
            lastfy=FY(d)
        px=lambda s: OCv[j,sidx[s]]
        for s in [s for s,(u,x) in div.items() if x<=d]:
            u,x=div.pop(s); sell(('d',s),u,px(s),sd,d); cnt['div_exit']+=1
        if j in pk:
            R=pk[j]; rank={s:k+1 for k,s in enumerate(R)}
            navo=cash+sum(u*px(s) for s,u in mom.items())+gold*gO[j]+sum(u*px(s) for s,(u,x) in div.items())
            slot=wm*navo/N
            if full:
                sel=[]
                for s in R:
                    if len(sel)>=N: break
                    if s in mom or px(s)<=1.5*slot: sel.append(s)
                    else: cnt['price_skip']+=1
                for s in [s for s in div if s in sel]:
                    u,x=div.pop(s); sell(('d',s),u,px(s),sd,d); cnt['div_force']+=1
                for s in list(mom):
                    if s not in sel: sell(('m',s),mom.pop(s),px(s),sm,d); cnt['ms']+=1
                tgtu={s:max(1,int(math.floor(slot/px(s)))) for s in sel}
                for s in list(mom):
                    if mom[s]>tgtu[s]: q=mom[s]-tgtu[s]; sell(('m',s),q,px(s),sm,d); mom[s]-=q; cnt['trim']+=1
                gt=int(math.floor(0.20*navo/gO[j]))
                if gold>gt: sell(('g','G'),gold-gt,gO[j],sm,d); gold=gt; cnt['gold']+=1
                for s in sel:
                    p=px(s); q=tgtu[s]-mom.get(s,0)
                    if q<=0: continue
                    if q*p*(1+BR+sm)>cash: q=int(math.floor(max(cash,0)/(p*(1+BR+sm))))
                    if q<=0: cnt['cash_skip']+=1; continue
                    if s not in mom: cnt['mb']+=1
                    else: cnt['topup']+=1
                    buy(('m',s),q,p,sm,d); mom[s]=mom.get(s,0)+q
                if gold<gt:
                    q=gt-gold
                    if q*gO[j]*(1+BR+sm)>cash: q=int(math.floor(max(cash,0)/(gO[j]*(1+BR+sm))))
                    if q>0: buy(('g','G'),q,gO[j],sm,d); gold+=q; cnt['gold']+=1
            else:
                kept=[s for s in mom if rank.get(s,10**9)<=K]
                for s in list(mom):
                    if s not in kept: sell(('m',s),mom.pop(s),px(s),sm,d); cnt['ms']+=1
                k=N-len(kept); kv=sum(mom[s]*px(s) for s in kept)
                Bud=max(0.0,wm*navo-kv); t=min(slot,Bud/k) if k>0 else 0
                cand=[]
                for s in R:
                    if s in mom: continue
                    if px(s)>1.5*slot: cand.append((s,False)); continue
                    cand.append((s,True))
                # gold band
                gw=gold*gO[j]/navo; gt=None
                if gold==0 or gw<0.15 or gw>0.25: gt=int(math.floor(0.20*navo/gO[j]))
                if gt is not None and gold>gt: sell(('g','G'),gold-gt,gO[j],sm,d); gold=gt; cnt['gold']+=1
                bought=0
                if k>0 and t>0:
                    for s,okp in cand:
                        if bought>=k: break
                        if not okp: cnt['price_skip']+=1; continue
                        p=px(s); q=int(math.floor(t/p)) or 1
                        if q*p*(1+BR+sm)>cash: q=int(math.floor(max(cash,0)/(p*(1+BR+sm))))
                        if q<=0: cnt['cash_skip']+=1; continue
                        if s in div:
                            u,x=div.pop(s); sell(('d',s),u,p,sd,d); cnt['div_force']+=1
                        buy(('m',s),q,p,sm,d); mom[s]=q; bought+=1; cnt['mb']+=1
                if gt is not None and gold<gt:
                    q=gt-gold
                    if q*gO[j]*(1+BR+sm)>cash: q=int(math.floor(max(cash,0)/(gO[j]*(1+BR+sm))))
                    if q>0: buy(('g','G'),q,gO[j],sm,d); gold+=q; cnt['gold']+=1
            if trace: trc.append(d)
        for (s,adv,ex) in ENT.get(d,[]):
            if s in mom or s in div or s not in sidx: cnt['div_skip']+=1; continue
            p=px(s)
            if not np.isfinite(p): cnt['div_skip']+=1; continue
            navo=cash+sum(u*px(k_) for k_,u in mom.items())+gold*gO[j]+sum(u*px(k_) for k_,(u,x) in div.items())
            a=min(0.15*navo,0.02*adv,max(cash,0)/(1+BR+sd)); q=int(math.floor(a/p))
            if q*p<5000: cnt['div_skip']+=1; continue
            buy(('d',s),q,p,sd,d); div[s]=(q,ex); cnt['div']+=1
        mv=sum(u*CCv[j,sidx[s]] for s,u in mom.items()); dvv=sum(u*CCv[j,sidx[s]] for s,(u,x) in div.items())
        nav=cash+mv+gold*gC[j]+dvv
        assert not (set(mom)&set(div))
        assert cash>=-0.02*nav,(d,cash,nav)
        assert all(isinstance(u,int) and u>0 for u in mom.values()) and isinstance(gold,int) and gold>=0
        navs.append((d,nav,cash,mv,gold*gC[j],dvv))
    t=settle(lastfy)
    df=pd.DataFrame(navs,columns=['date','nav','cash','mom','gold','div']).set_index('date')
    if tax: df.iloc[-1,0]-=t
    return df,cnt,D,taxpaid
def stats(nav,a,b):
    s=nav[(nav.index>=a)&(nav.index<=b)]; prev=nav[nav.index<a]
    base=prev.iloc[-1] if len(prev) else NAV0
    t0=prev.index[-1] if len(prev) else s.index[0]-pd.Timedelta(days=1)
    yrs=(s.index[-1]-t0).days/365.25
    rr=pd.concat([pd.Series([base]),s.reset_index(drop=True)]).pct_change().dropna()
    pk_=np.maximum.accumulate(np.r_[base,s.values]); dd=(np.r_[base,s.values]/pk_-1).min()
    return dict(cagr=round((s.iloc[-1]/base)**(1/yrs)-1,4),vol=round(rr.std()*np.sqrt(252),4),sharpe=round(rr.mean()/rr.std()*np.sqrt(252),2),mdd=round(float(dd),4))
P={'P1':('2015-01-01','2019-12-31'),'P2':('2020-01-01','2024-12-31'),'PRE':('2015-01-01','2024-12-31'),'HO':('2025-01-01','2030-01-01'),'ALL':('2015-01-01','2030-01-01')}
def underwater_months(nav):
    pk_=nav.cummax(); uw=nav<pk_; best=0; st=None
    for d,u in uw.items():
        if u and st is None: st=d
        if not u and st is not None: best=max(best,(d-st).days); st=None
    if st is not None: best=max(best,(nav.index[-1]-st).days)
    return round(best/30.44,1)
if __name__=='__main__':
    which=sys.argv[1:] or [v+c for v in VAR for c in ['_1L','_2L']]
    out={}
    nf=pd.read_parquet(B+'r31/pkg/nifty_spot_daily.parquet'); nf['date']=pd.to_datetime(nf['date']); nt=nf.set_index('date')['c']
    nt=nt*np.exp(np.log(1.013)/365.25*(nt.index-nt.index[0]).days)
    nt=nt[nt.index>=dates[min(RK['M2'])-1]]
    NAV0=nt.iloc[0]; out['niftytr']={k:stats(nt[nt.index>dates[min(RK['M2'])-1]],*v) for k,v in P.items()}
    for name in which:
        v,c=name.split('_'); n0={'1L':100000,'2L':200000,'50L':5000000}[c]; NAV0=n0
        df,cnt,D,_=run(v,n0); df.to_csv(OUT+'box_%s_daily.csv'%name)
        o={'base':{p:stats(df.nav,*x) for p,x in P.items()}}
        d2,_,_,_=run(v,n0,slipm=2.0); o['x2']={p:stats(d2.nav,*P[p])['cagr'] for p in ['PRE','HO']}
        d3,_,_,tp=run(v,n0,tax=True); o['post_tax']={p:stats(d3.nav,*P[p])['cagr'] for p in ['PRE','HO','ALL']}; o['tax_fy']={int(k):round(x) for k,x in tp.items()}
        o['ex_gold']={}
        for gr in [0.0,0.10]:
            d4,_,_,_=run(v,n0,goldover=gr); o['ex_gold']['g%d'%int(gr*100)]=stats(d4.nav,*P['HO'])['cagr']
        yrs=(df.index[-1]-df.index[0]).days/365.25
        avgnav=df.nav.groupby(df.index.year).mean()
        dpdr=np.mean([D['dpy'].get(y,0)/avgnav[y] for y in avgnav.index]); cdr=np.mean([D['cy'].get(y,0)/avgnav[y] for y in avgnav.index])
        roll=(df.nav/df.nav.shift(252)-1).min()
        o['diag']=dict(sells_per_year=round(cnt['sells']/yrs,1),dp_total_rs=round(D['dp']),dp_drag_pct_yr=round(100*dpdr,2),cost_total_rs=round(D['cost']),cost_drag_pct_yr=round(100*cdr,2),
            price_skip_pct=round(100*cnt['price_skip']/max(1,cnt['mb']+cnt['price_skip']),1),cash_skips=cnt['cash_skip'],mom_buys=cnt['mb'],mom_sells=cnt['ms'],trims=cnt['trim'],topups=cnt['topup'],gold_trades=cnt['gold'],
            div_trades=cnt['div'],div_skips=cnt['div_skip'],div_force=cnt['div_force'],worst_roll_12m=round(float(roll),4),longest_uw_months=underwater_months(df.nav),
            avg_cash_pct=round(100*(df.cash/df.nav).mean(),1),avg_div_pct=round(100*(df['div']/df.nav).mean(),1),avg_gold_pct=round(100*(df.gold/df.nav).mean(),1),end_nav=round(df.nav.iloc[-1]))
        out[name]=o; print(name,json.dumps(o),flush=True)
    json.dump(out,open(OUT+'box_results%s.json'%('_'+'_'.join(which) if sys.argv[1:] else ''),'w'),indent=1)
