# stream.py scratch codec out.pt kind(b|x) h1 h2 minutes [key=value ...] : training on an endless stream of fresh samples. Worker processes run the
# codec on random training crops and write every sample; the trainer mixes them into a large pool on the GPU and throws the files away.
import sys,os,time,subprocess,threading,queue,glob,numpy as np,torch,torch.nn as nn
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from train6 import *
S,codec,out,kind,h1,h2,mins=sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],int(sys.argv[5]),int(sys.argv[6]),float(sys.argv[7]); kv=dict(a.split('=') for a in sys.argv[8:]); g_=lambda k,d:type(d)(kv.get(k,d))
lr,wd,drop,mix,floor,every,procs,cap,seed,init=g_('lr',2e-3),g_('wd',2e-2),g_('drop',0.1),g_('mix',0.3),g_('floor',25),g_('every',60.0),g_('procs',7),g_('cap',7.0),g_('seed',0),g_('init','')
D='mps'; torch.manual_seed(seed); rng=np.random.default_rng(seed); G=range(4,13) if kind=='x' else range(0,4); C=int(cap*1e6) if kind=='b' else int(cap*1e6*4/9); X={g:torch.zeros((C,NF),dtype=torch.int16,device=D) for g in G}; Y={g:torch.zeros((C,3),device=D) for g in G}; n={g:0 for g in G}; seen=0
hold=set(open(S+'/nn/val.txt').read().split()); files=[]
for l in open(S+'/nn/list6.txt'):
    f=l.split()[0]; f=f if f.startswith('/') else S+'/'+f; b=os.path.basename(f)[:-4]
    if '/dev/' in f or b.rsplit('.',1)[0] in hold or not os.path.exists(f): continue
    if (b'cfa 6' in open(f,'rb').read(60))==(kind=='x'): files.append(f)
print(len(files),'training crops',fit_to_go(floor),kv,flush=True); Q=queue.Queue(maxsize=6); stop=threading.Event(); tmp=os.path.dirname(os.path.abspath(out))+'/q'; os.makedirs(tmp,exist_ok=True); lock=threading.Lock(); todo=[]
def clean(a): a=a[((np.abs(a['lo'])<1e6)|(np.abs(a['hi'])<1e6))&np.isfinite(a['c'])]; return {int(g):(np.ascontiguousarray(r['f']),np.stack([r['lo'],r['hi'],r['c']],1).clip(-1e6,1e6).astype('f4')) for g in np.unique(a['g']) if int(g) in n for r in [a[a['g']==g]]}
def work(k):
    while not stop.is_set():
        with lock:
            if not todo: todo.extend(rng.permutation(files).tolist())
            f=todo.pop()
        o='%s/%s.%d.bin'%(tmp,kind,k)
        try:
            subprocess.run(['nice','-n','10',codec,'size',f],env={**os.environ,'RN_SUB':str(g_('sub',96)),'RN_DUMP':o},stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True); a=clean(np.fromfile(o,dt)); os.unlink(o)
        except Exception as e: print('skipped',os.path.basename(f),repr(e)[:100],flush=True); continue
        while not stop.is_set():
            try: Q.put(a,timeout=1); break
            except queue.Full: pass
def pour(a):
    global seen
    for g,r in a.items():
        k=len(r[0]); f=torch.from_numpy(r[0]).to(D); y=torch.from_numpy(r[1]).to(D); m=min(k,C-n[g])
        if m: X[g][n[g]:n[g]+m]=f[:m]; Y[g][n[g]:n[g]+m]=y[:m]; n[g]+=m
        if k>m: i=torch.randint(0,C,(k-m,),device=D); X[g][i]=f[m:]; Y[g][i]=y[m:]
        seen+=k
t0=time.time()
for f in sorted(glob.glob(S+'/nn/t6/*.bin')):
    if (os.path.basename(f).startswith('Fujifilm_X'))!=(kind=='x'): continue
    pour(clean(np.fromfile(f,dt)))
val=[(k,a) for k,a in load(sorted(glob.glob(S+'/nn/v6/*.bin')),0.35,rng) if (4<=a['g'].max()<13)==(kind=='x')]; print('pool',sum(n.values()),'validation files',len(val),'load %.0fs'%(time.time()-t0),flush=True)
ths=[threading.Thread(target=work,args=(k,),daemon=True) for k in range(procs)]; [t.start() for t in ths]
B,M=4096,8; gs=list(G); m=Net(h1,h2,drop).to(D); em=Net(h1,h2).to(D)
if init: m.load_state_dict(torch.load(init,map_location=D,weights_only=True)['sd'])
opt=torch.optim.AdamW(m.parameters(),lr,weight_decay=wd); T=mins*60; k=0; acc=[]; best=9; e0=0.0; st=out[:-3]+'.state'
if os.path.exists(st): c=torch.load(st,map_location=D,weights_only=False); m.load_state_dict(c['m']); em.load_state_dict(c['em']); opt.load_state_dict(c['opt']); k,e0,best=c['k'],c['e'],c['best']; print('resumed at step',k,'%.0fs'%e0,flush=True)
else: em.load_state_dict(m.state_dict())
t0=time.time(); ve=0; nxt=e0+every; halt=False; warm=300
while (e:=e0+time.time()-t0-ve)<T and not halt:
    for q in opt.param_groups: q['lr']=lr*min(1,(k+1)/warm)*(0.5+0.5*np.cos(np.pi*min(1,e/T)))+2e-6
    c=rng.choice(gs,M); ii=[torch.randint(0,n[g],(B,),device=D) for g in c]; x=torch.stack([X[g][i] for g,i in zip(c,ii)]).float()/1024; y=torch.stack([Y[g][i] for g,i in zip(c,ii)])
    p=prob(m(x,torch.tensor(c,device=D)),y[...,0],y[...,1]); L=(1-mix)*(-torch.log2(p)).clamp_max(24).mean()+mix*2*blend(p,y[...,2]).clamp_max(24).mean()
    L.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step(); opt.zero_grad(set_to_none=True); k+=1
    if k%5==0:
        with torch.no_grad(): torch._foreach_lerp_(list(em.parameters()),list(m.parameters()),0.01 if k>1000 else 0.1)
    if k%20==0:
        with torch.no_grad(): acc.append((blend(p,y[...,2])-y[...,2]).mean().item())
    if k%8==0 and not Q.empty(): pour(Q.get())
    if e>=nxt or e>T-0.5:
        t1=time.time(); r=score(em,val,D); al,bl=(r[1],r[3]) if kind=='x' else (r[0],r[2]); v=bl; s,ok=fit_to_go(floor); print('%6d %4.0fs fresh %5.0fM train blend %+.4f | held-back alone %+.4f blend %+.4f%s  %s'%(k,e,seen/1e6,np.mean(acc[-60:]),al,bl,' *' if v<best else '',s),flush=True)
        if v<best: best=v; torch.save(dict(h1=h1,h2=h2,sd=em.state_dict()),out)
        halt=not ok; torch.save(dict(m=m.state_dict(),em=em.state_dict(),opt=opt.state_dict(),k=k,e=e,best=best),st); nxt=e+every; ve+=time.time()-t1
stop.set(); c=torch.load(out,map_location=D,weights_only=True); em.load_state_dict(c['sd']); print('steps',k,'halted' if halt else 'finished',flush=True)
dv=[(a,b) for a,b in load(sorted(glob.glob(S+'/nn/d6/*.bin')),0.3,rng) if (4<=b['g'].max()<13)==(kind=='x')]; score(em,dv,D,True); [t.join(30) for t in ths]
