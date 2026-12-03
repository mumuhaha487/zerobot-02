"""Shared afferents, four effectors, a learned graph and a frozen motor circuit."""
import os
import numpy as np
from wta import advance

F=np.float32
FEATURES=np.vstack((np.eye(8)[:5],np.eye(8)*.82+np.roll(np.eye(8),1,axis=1)*.18)).astype(F)
PERSIST=('ws','counts','r','anchor','cost')
ARMS=('full','no_mb','no_body','neither')
CONFIG={'strength':float(os.environ.get('R3_WTA_GAIN','1.6')),'mb_gain':65.,'baseline_plan':.18,'body_lr':.34}


class Brain:
    def __init__(self,n,kind='snn'):
        if kind not in ('snn','rate'):raise ValueError(kind)
        self.n=int(n);self.kind=kind;self.arm='full';self.strength=CONFIG['strength'];self.learning=True
        self.ws=np.full((n,8,4),.54,F);self.counts=np.zeros((n,13,4,17),F)
        self.r=np.zeros((n,4),F);self.anchor=self.r.copy();self.cost=np.full((n,13,4),.018,F)
        self.w=self.ws.copy();self.fast_reset()

    def fast_reset(self,mask=None):
        if mask is not None:
            for a in (self.motor,self.e,self.base):a[mask]=0
            return
        self.i=np.arange(self.n);self.motor=np.zeros((self.n,4),F);self.e=np.zeros_like(self.w);self.base=np.zeros(self.n,F)
        self._price=np.zeros_like(self.motor);self._cached=False;self.backups=0;self.decisions=0;self.gated=0;self._clock=0

    def as_arrays(self):return {k:getattr(self,k).copy() for k in PERSIST}

    @classmethod
    def from_arrays(cls,arrays,kind='snn'):
        if set(arrays)!=set(PERSIST):raise ValueError('invalid cold whitelist')
        a=cls(len(arrays['ws']),kind)
        for k in PERSIST:
            x=np.asarray(arrays[k]);ref=getattr(a,k)
            if x.shape!=ref.shape or x.dtype!=F or not np.isfinite(x).all():raise ValueError(k)
            setattr(a,k,x.copy())
        a.w=a.ws.copy();return a

    def take(self,indices):
        ix=np.asarray(indices,dtype=int).reshape(-1); b=Brain.__new__(Brain)
        b.n=len(ix);b.kind=self.kind;b.arm=self.arm;b.strength=self.strength;b.learning=self.learning
        for k in (*PERSIST,'w'):setattr(b,k,getattr(self,k)[ix].copy())
        b.fast_reset();return b

    def replicate(self,repeats):return self.take(np.repeat(np.arange(self.n),repeats))

    def mode(self,arm):
        if arm=='rate':arm='full'
        if arm not in ARMS:raise ValueError(arm)
        self.arm=arm
        if arm in ('no_body','neither'):
            self.ws.fill(.54);self.w.fill(.54);self.e.fill(0)
        self._cached=False
        return self

    def freeze(self):self.learning=False;self._cached=False;return self

    def consolidate(self,fraction):
        if self.learning and self.arm not in ('no_body','neither'):self.ws+=fraction*(self.w-self.ws)

    def _backup(self,ix):
        # Unobserved actions cannot create fictitious paths. Terminals end the rollout.
        c=self.counts[ix];nsa=c.sum(3);p=c/np.maximum(1,nsa)[:,:,:,None]
        q1=np.einsum('bsak,bk->bsa',p[:,:,:,13:],self.r[ix])-self.cost[ix]
        best=np.where(nsa>0,q1,-1.).max(2);best=np.where(best>-1.,best,0.)
        q=q1+.94*np.einsum('bsak,bk->bsa',p[:,:,:,:13],best)
        self._q[ix]=q;self._valid[ix]=True;self.backups+=len(ix)

    def choose_probs(self,s,price,mask=None,sensory=None,offset=None,duration_ms=200):
        s=np.broadcast_to(np.asarray(s,int),(self.n,));price=np.broadcast_to(np.asarray(price,F),(self.n,4))
        x=FEATURES[s] if sensory is None else np.broadcast_to(np.asarray(sensory,F),(self.n,8))
        drive=np.clip(np.einsum('bj,bja->ba',x,self.w),.05,1.55);v=np.zeros_like(drive)
        if self.kind=='snn':
            count=np.zeros_like(v)
            for _ in range(6):
                v=.7165313*v+drive;sp=v>=1.;v-=sp;count+=sp
            h=.98*(count+v)
        else:
            for _ in range(6):v=.7165313*v+drive
            h=1.72*v
        self._clock+=1;self.decisions+=self.n
        if self.arm not in ('no_mb','neither'):
            surprise=np.max(np.abs(self.r-self.anchor),axis=1)
            if not self._cached:
                self._q=np.zeros((self.n,13,4),F);self._valid=np.zeros(self.n,bool);self._cached=True
            if self.learning and self._clock%8==0:self._valid[:]=False
            visible=h if mask is None else h[:,np.asarray(mask,bool)]
            broad=np.exp(-1.35*np.ptp(visible,axis=1));mismatch=np.clip((surprise-.030)/.080,0.,1.)
            conf=1-np.exp(-self.counts[self.i,s].sum((1,2))/18.)
            lit=conf*np.maximum(broad,mismatch)>.13
            if np.any(lit&~self._valid):self._backup(np.flatnonzero(lit&~self._valid))
            arb=conf*lit*np.maximum(CONFIG['baseline_plan']*broad,mismatch)
            q=self._q[self.i,s];h=(1-arb[:,None])*h+arb[:,None]*CONFIG['mb_gain']*(q-q.mean(1)[:,None])
            self.gated+=int(lit.sum())
        h=h-22.*price
        if offset is not None:h=h+np.asarray(offset)
        p,self.motor=advance(h,self.motor,mask=mask,duration_ms=duration_ms,strength=self.strength)
        uniform=.25 if mask is None else np.asarray(mask,F)/np.count_nonzero(mask)
        self._price=price
        return .90*p+.10*uniform

    def event(self,s,a,nexts,terminal,p,sensory=None):
        if not self.learning:return
        s=np.asarray(s,int);a=np.asarray(a,int);term=np.asarray(terminal,int)
        dest=np.where(term>=0,13+term,np.asarray(nexts,int));self.counts[self.i,s,a,dest]+=1
        self.cost[self.i,s,a]+=.08*(self._price[self.i,a]-self.cost[self.i,s,a])
        x=FEATURES[s] if sensory is None else np.broadcast_to(np.asarray(sensory,F),(self.n,8))
        if self.arm not in ('no_body','neither'):
            dp=-np.array(p,dtype=F);dp[self.i,a]+=1
            self.e*=np.exp(-.2/1.2);self.e+=.82*x[:,:,None]*dp[:,None,:]

    def _outcomes(self,k,a):
        k=np.broadcast_to(np.asarray(k,int),(self.n,));a=np.broadcast_to(np.asarray(a,F),(self.n,));ok=k>=0
        i=self.i[ok];j=k[ok];self.r[i,j]+=.14*(a[ok]-self.r[i,j]);self.anchor[i,j]+=.003*(a[ok]-self.anchor[i,j])

    def credit(self,terminal,amount,net):
        if not self.learning:return
        self._outcomes(terminal,amount);d=np.asarray(net,F)-self.base;self.base+=.025*d
        if self.arm not in ('no_body','neither'):
            self.w+=CONFIG['body_lr']*d[:,None,None]*self.e;np.clip(self.w,.14,1.08,out=self.w)

    def passive(self,kind,amount):
        # Sensory-only experience: same value estimator, no selected motor pair.
        self._outcomes(kind,amount);self._cached=False
