# train6.py scratch out.pt h1 h2 minutes [key=value ...] : network trained partly on its own cost and partly on the cost of
# an even blend with the codec's own estimate; scores itself on held-back photos, keeps the best averaged weights, can resume,
# and stops by itself when the battery runs low, the lid is shut or the Mac reports heat.
import sys,glob,time,os,subprocess,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
NF,K,NC=179,4,14; dt=np.dtype([('f','<i2',NF),('lo','<f4'),('hi','<f4'),('c','<f4'),('g','<f4')])
class Net(nn.Module):
    def __init__(s,h1,h2,drop=0.0,dh=0.0):
        super().__init__(); s.drop=drop; s.dh=dh; s.w1=nn.Parameter(torch.randn(NC,NF,h1)*0.03); s.b1=nn.Parameter(torch.zeros(NC,1,h1)); s.sk=nn.Parameter(torch.zeros(NC,NF,1)); s.l2=nn.Linear(h1,h2); s.l3=nn.Linear(h2,h2); s.o=nn.Linear(h2,3*K)
        nn.init.zeros_(s.o.weight); s.o.bias.data=torch.tensor([0.,0,0,0, -.3,-.1,.1,.3, .6,.4,.4,-.5])
    def forward(s,x,g):
        x=x.clamp(-6,6)*0.5
        if s.training and s.drop>0: # drop whole wide-context features so the network cannot lean on any one of them
            k=(torch.rand(x.shape[0],x.shape[1],NF-112,device=x.device)>s.drop).float(); x=torch.cat([x[...,:112],x[...,112:]*k],-1)
        h=F.relu(torch.baddbmm(s.b1[g],x,s.w1[g]))
        if s.training and s.dh>0: h=h*((torch.rand_like(h)>s.dh).float()/(1-s.dh))
        h=F.relu(s.l2(h)); h=h+F.relu(s.l3(h)); o=s.o(h); return torch.cat([o[...,:K],o[...,K:2*K]+torch.bmm(x,s.sk[g]),o[...,2*K:]],-1)
def prob(o,lo,hi):
    w=torch.softmax(o[...,:K],-1); s=torch.exp(o[...,2*K:].clamp(-4,6)); a=(lo[...,None].clamp(-60,60)-o[...,K:2*K])*s; b=(hi[...,None].clamp(-60,60)-o[...,K:2*K])*s
    f=a>0; a,b=torch.where(f,-b,a),torch.where(f,-a,b); p=(torch.sigmoid(b)-torch.sigmoid(a)).clamp_min(1e-9); return (w*p).sum(-1).clamp_min(1e-9)*(1-2e-5)+1e-7
def bits(o,lo,hi): return -torch.log2(prob(o,lo,hi))
def blend(p,c): return -torch.log2(0.5*p+0.5*torch.exp2(-c.clamp(0,30)))
def load(files,keep=1.0,rng=None):
    out=[]
    for f in files:
        a=np.fromfile(f,dt)
        if keep<1: a=a[rng.random(len(a))<keep]
        out.append((os.path.basename(f)[:-4],a))
    return out
@torch.no_grad()
def score(m,sets,D,show=False):
    m.eval(); r=[]
    for name,a in sets:
        s=0; z=0
        for g in np.unique(a['g']):
            ii=np.flatnonzero(a['g']==g); gg=torch.tensor([int(g)],device=D)
            for j in np.array_split(ii,max(1,len(ii)//65536)):
                p=prob(m(torch.from_numpy(a['f'][j]).to(D).float()[None]/1024,gg)[0],torch.from_numpy(a['lo'][j].copy()).to(D),torch.from_numpy(a['hi'][j].copy()).to(D)); s-=torch.log2(p).sum().item(); z+=blend(p,torch.from_numpy(a['c'][j].copy()).to(D)).sum().item()
        c=a['c'].mean(); r.append((4<=a['g'].max()<13,s/len(a)-c,z/len(a)-c))
        if show: print('  %-26s codec %.4f net %+.4f blend %+.4f'%(name,c,r[-1][1],r[-1][2]),flush=True)
    m.train(); av=lambda k,x:float(np.mean([q[k] for q in r if q[0]==x] or [0])); return av(1,False),av(1,True),av(2,False),av(2,True)
def fit_to_go(floor):
    try:
        b=subprocess.run(['pmset','-g','batt'],capture_output=True,text=True).stdout; t=subprocess.run(['pmset','-g','therm'],capture_output=True,text=True).stdout; l=subprocess.run(['ioreg','-r','-k','AppleClamshellState','-d','1'],capture_output=True,text=True).stdout
    except Exception: return 'unknown',True
    q=int(b.split('%')[0].split()[-1]) if '%' in b else 100; bad=[]
    if 'discharging' in b and q<floor: bad.append('battery %d%%'%q)
    if '"AppleClamshellState" = Yes' in l: bad.append('lid shut')
    for x in t.splitlines():
        if 'CPU_Speed_Limit' in x and int(x.split('=')[1])<70: bad.append('heat')
    return ', '.join(bad) or 'battery %d%%'%q,not bad
if __name__=='__main__':
    S,out,h1,h2,mins=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]); kv=dict(a.split('=') for a in sys.argv[6:]); g_=lambda k,d:type(d)(kv.get(k,d))
    lr,wd,drop,dh,xshare,frac,mix,floor,every=g_('lr',2e-3),g_('wd',2e-2),g_('drop',0.1),g_('dh',0.0),g_('xshare',0.35),g_('frac',1.0),g_('mix',0.5),g_('floor',40),g_('every',60.0); D='mps'; torch.manual_seed(0); rng=np.random.default_rng(0); t0=time.time(); parts={}
    print(fit_to_go(floor),kv,flush=True)
    for f in sorted(glob.glob(S+'/nn/t6/*.bin')):
        a=np.fromfile(f,dt); a=a[(np.abs(a['lo'])<1e6)|(np.abs(a['hi'])<1e6)]
        if frac<1: a=a[rng.random(len(a))<frac]
        for g in np.unique(a['g']): parts.setdefault(int(g),[]).append(a[a['g']==g])
    X={};Y={}
    for g in list(parts):
        p=parts.pop(g); n=sum(map(len,p)); q=rng.permutation(n); f=np.empty((n,NF),'<i2'); y=np.empty((n,3),'<f4'); o=0
        while p: a=p.pop(); k=q[o:o+len(a)]; f[k]=a['f']; y[k]=np.stack([a['lo'],a['hi'],a['c']],1).clip(-1e6,1e6); o+=len(a)
        X[g]=torch.from_numpy(f).to(D); Y[g]=torch.from_numpy(y).to(D); del f,y,p
    n={g:len(X[g]) for g in X}; val=load(sorted(glob.glob(S+'/nn/v6/*.bin')),0.35,rng); print('samples',n,sum(n.values()),'validation files',len(val),'load %.0fs'%(time.time()-t0),flush=True)
    B,M=4096,8; gs=list(X); pr=np.array([n[g] for g in gs],float); xt=np.array([4<=g<13 for g in gs])
    if xt.any() and (~xt).any(): pr[xt]*=xshare/pr[xt].sum(); pr[~xt]*=(1-xshare)/pr[~xt].sum()
    pr/=pr.sum(); pos={g:0 for g in gs}; m=Net(h1,h2,drop,dh).to(D); em=Net(h1,h2).to(D); opt=torch.optim.AdamW(m.parameters(),lr,weight_decay=wd); T=mins*60; k=0; acc=[]; best=9; bad=0; e0=0.0; st=out[:-3]+'.state'
    if os.path.exists(st): c=torch.load(st,map_location=D,weights_only=False); m.load_state_dict(c['m']); em.load_state_dict(c['em']); opt.load_state_dict(c['opt']); k,e0,best=c['k'],c['e'],c['best']; print('resumed at step',k,'%.0fs'%e0,flush=True)
    else: em.load_state_dict(m.state_dict())
    t0=time.time(); ve=0; nxt=e0+every; stop=False
    while (e:=e0+time.time()-t0-ve)<T and not stop:
        for q in opt.param_groups: q['lr']=lr*min(1,(k+1)/300)*(0.5+0.5*np.cos(np.pi*min(1,e/T)))+2e-6
        c=rng.choice(gs,M,p=pr); xs=[];ys=[]
        for g in c: i=pos[g]; pos[g]=i+B if i+2*B<=n[g] else 0; xs.append(X[g][i:i+B]); ys.append(Y[g][i:i+B])
        x=torch.stack(xs).float()/1024; y=torch.stack(ys); p=prob(m(x,torch.tensor(c,device=D)),y[...,0],y[...,1]); L=(1-mix)*(-torch.log2(p)).clamp_max(24).mean()+mix*2*blend(p,y[...,2]).clamp_max(24).mean()
        L.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step(); opt.zero_grad(set_to_none=True); k+=1
        if k%5==0:
            with torch.no_grad(): torch._foreach_lerp_(list(em.parameters()),list(m.parameters()),0.01 if k>1000 else 0.1)
        if k%20==0:
            with torch.no_grad(): acc.append((blend(p,y[...,2])-y[...,2]).mean().item())
        if e>=nxt or e>T-0.5:
            t1=time.time(); r=score(em,val,D); v=0.6*r[2]+0.4*r[3]; s,ok=fit_to_go(floor); print('%6d %4.0fs train blend %+.4f | held-back alone %+.4f %+.4f  blend Bayer %+.4f X-Trans %+.4f%s  %s'%(k,e,np.mean(acc[-60:]),*r,' *' if v<best else '',s),flush=True)
            if v<best: best=v; bad=0; torch.save(dict(h1=h1,h2=h2,sd=em.state_dict()),out)
            else: bad+=1
            stop=not ok or bad>=4; torch.save(dict(m=m.state_dict(),em=em.state_dict(),opt=opt.state_dict(),k=k,e=e,best=best),st); nxt=e+every; ve+=time.time()-t1
    c=torch.load(out,map_location=D,weights_only=True); em.load_state_dict(c['sd']); print('steps',k,'epochs %.1f'%(k*B*M/sum(n.values())),flush=True)
    dv=load(sorted(glob.glob(S+'/nn/d6/*.bin')),0.3,rng); print('tuning crops: alone %+.4f %+.4f blend %+.4f %+.4f'%score(em,dv,D,True),flush=True)
