# check.py : numerical checks of every formula in the theory sections. Needs numpy. Runs in a few seconds.
import numpy as np
from math import log, log2, pi, e, sqrt, erf, floor, exp
rng=np.random.default_rng(1); L2E=log2(e)
Phi=np.vectorize(lambda t:0.5*(1+erf(t/sqrt(2))))
H=lambda p:float(-(p[p>0]*np.log2(p[p>0])).sum())
print('1. floor of a rounded Gaussian: mean over the position of s, h(E+U), lower and upper bound, spread over s')
for sg in (.2,.3,.5,1,2,6.5):
    m=int(8*sg)+3; k=np.arange(-m,m+1); hs=[]
    for s in (np.arange(400)+.5)/400: c=Phi((np.arange(-m,m+2)-.5-s)/sg); hs.append(H(np.diff(c)))
    t=np.linspace(-m,m,400001); g=0.5*(np.vectorize(erf)((t[::40]+.5)/sg/sqrt(2))-np.vectorize(erf)((t[::40]-.5)/sg/sqrt(2))); dt=(t[1]-t[0])*40; h=float(-(g[g>0]*np.log2(g[g>0])).sum()*dt)
    lo,up=.5*log2(2*pi*e*sg**2+1),.5*log2(2*pi*e*(sg**2+1/12)); print(f'  sigma {sg}: mean H {np.mean(hs):.5f}  h(E+U) {h:.5f}  bounds {lo:.5f} {up:.5f} ok {lo<=h+1e-6<=up+2e-6}  gap {up-lo:.5f} (0.018/s^2 = {.018/sg**2:.5f})  H-range {max(hs)-min(hs):.6f}')
print('2. photon noise plus read noise: exact mean floor, Gaussian formula with 1/12, minus the skewness term')
from math import lgamma
for nu in (3,10,30,100,1000):
    for rho in (1,2,3):
        for K in (.5,2.0):
            n=np.arange(0,int(nu+12*sqrt(nu)+20)); pn=np.exp(n*log(nu)-nu-np.array([lgamma(i+1) for i in n])); sr=K*rho; hs=[]
            lo,hi=int(K*0-8*sr-3),int(K*n[-1]+8*sr+4); ks=np.arange(lo,hi+1)
            for s in (np.arange(20)+.5)/20:
                c=np.zeros(len(ks)+1)
                for i,p in zip(n,pn):
                    if p>1e-14: c+=p*0.5*(1+np.vectorize(erf)((ks[0]-.5+np.arange(len(ks)+1)-s-K*i)/sr/sqrt(2)))
                hs.append(H(np.diff(c)))
            var=K*K*(nu+rho*rho); G=.5*log2(2*pi*e*(var+1/12)); J=L2E/12*nu**2/(nu+rho**2)**3
            if K==2.0 or nu<=30: print(f'  {nu} electrons, read {rho}, K {K}: exact {np.mean(hs):.4f}  Gauss {G:.4f}  diff {G-np.mean(hs):+.4f}  skewness term {J:.4f}')
print('3. cost of a 1/f^2 scene: closed form against the sum over a 768 x 768 grid')
N=768; w=2*pi*np.fft.fftfreq(N); r2=w[:,None]**2+w[None,:]**2; r2[0,0]=np.inf
for q in (.003,.01,.03,.1,.3,1,3): print(f'  q {q}: closed {.5*(log2(1+q)+q*log2(1+1/q)):.4f}  grid {.5*np.log2(1+4*pi*q/r2).mean():.4f}')
print('4. digital gain: exact loss against Delta(g*) and the bounds, worst of many random cases')
xl=lambda n:0 if n==0 else n*log2(n)
def Delta(g): n=floor(1/g+1e-12); a=1/g-n; return log2(g)+g*((1-a)*xl(n)+a*xl(n+1))
worst=[0,9,0]; 
for _ in range(4000):
    g=float(np.exp(rng.uniform(log(.15),log(6)))); c=rng.uniform(0,1); s=float(np.exp(rng.uniform(log(.5),log(60)))); mu=rng.uniform(0,50); R=int(40*s)+60
    v=np.arange(-R,R+1); F=1/(1+np.exp(-np.clip((np.arange(-R,R+2)-.5-mu)/s,-700,700))); q=np.diff(F); q/=q.sum()
    kk=np.arange(floor((-R-c)/g)-2,int((R-c)/g)+3); x=np.floor(g*kk+c).astype(int); x=x[(x>=-R)&(x<=R)]; n=np.bincount(x+R,minlength=2*R+1)
    Z=float((n*q).sum()); p=n*q/Z; D=float((p[p>0]*np.log2(p[p>0]/q[p>0])).sum()); qm=q.max()
    worst[0]=max(worst[0],abs(Z-1/g)/qm); worst[2]=max(worst[2],abs(D-Delta(1/Z)))
    if g>=1: lam=q[n>0].sum(); worst[1]=min(worst[1],log2(1/lam)-(log2(g)-log2(1+g*qm)))
print(f'  largest |Z - 1/g| / q_max = {worst[0]:.4f} (must be <= 1); smallest margin of the lower bound for g >= 1: {worst[1]:.5f} (must be >= 0); largest |D - Delta(1/Z)| = {worst[2]:.2e}')
print('  Delta:',' '.join(f'{g}:{Delta(g):.3f}' for g in (.4,.5,.55,.65,.75,.85,.93,1,1.1,1.25,1.5,2,2.5,3,4)))
print('5. memory of a field and the price of learning')
def mem(lh,lv):
    a,b=1/(1-lv),1/(1-lv*lv); W1=4*(a*(1+lh)/(1-lh)+lh/(1-lh)); W2=4*(b*(1+lh*lh)/(1-lh*lh)+lh*lh/(1-lh*lh)); return W1*W1/W2
for nm,lh,lv,p in (('1',.95,.97,112),('2',.80,.90,60),('3',.60,.75,18),('4',.80,.90,76)): n=mem(lh,lv); print(f'  field {nm}: memory {n:.0f} samples, {p} unknowns, {p/(2*n)*L2E:.4f} bits, exact form {.5*log2(1+p/n):.4f}')
for nm,lh,lv,p in (('3',.60,.75,18),('2',.80,.90,60)):
    rows=int(log(1e-4)/log(lv)); J=int(log(1e-4)/log(lh)); wt=np.concatenate([lv**i*lh**np.abs(np.arange(-J,J+1)) for i in range(rows)]+[lh**np.arange(1,J+1)]); wt=np.repeat(wt,4); wt=wt[wt>1e-4]; ex=[]
    for _ in range(300 if p<30 else 40):
        Z=rng.standard_normal((len(wt),p)); y=rng.standard_normal(len(wt)); b=np.linalg.solve(Z.T@(Z*wt[:,None]),Z.T@(wt*y)); ex.append((b*b).sum())
    print(f'  field {nm}, simulated: excess error variance {np.mean(ex):.4f} of the noise, p/n = {p/mem(lh,lv):.4f}')
