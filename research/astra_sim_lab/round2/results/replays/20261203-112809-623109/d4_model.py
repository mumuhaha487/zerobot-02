"""D4 resource transducers and batched event-LIF bodies. No candidate in training."""
import numpy as np

K, EMPTY = 4, 4
LAW_SEED=270131


def make_law():
    g=np.random.default_rng(LAW_SEED)
    product=g.permutation(K)
    compatible=np.full((K+1,K),-1,dtype=int)
    for material in range(K):
        sockets=g.choice(K,2,replace=False)
        compatible[material,sockets]=g.choice(K,2,replace=False)
    utility=g.permutation([-.045,.035,.090,.190])
    return product,compatible,utility


PRODUCT,COMPAT,UTILITY=make_law()


class Body:
    def __init__(self,seeds):
        # Each seed gets a different initial body; counterfactual arms copy it exactly.
        self.w=np.stack([np.random.default_rng([s,66]).normal(.54,.025,(5,K)) for s in seeds])
        self.e=np.zeros_like(self.w)
        self.assoc=np.zeros((*self.w.shape,K)); self.value=np.zeros((len(seeds),K))
        self.base=np.zeros(len(seeds)); self.n=len(seeds); self.idx=np.arange(self.n)

    def replicate(self,n):
        b=Body.__new__(Body)
        for k in ('w','e','assoc','value','base'):
            setattr(b,k,np.repeat(getattr(self,k),n,axis=0))
        b.n=self.n*n; b.idx=np.arange(b.n); b.e.fill(0)
        return b

    def prob(self,material,price):
        # Six volleys, 5 ms apart. Four motor LIF cells integrate the active afferent.
        association=self.assoc[self.idx,material]; predicted=np.einsum('bak,bk->ba',association,self.value)
        drive=np.clip(self.w[self.idx,material] + 2.2*predicted, .1,1.5)
        voltage=np.zeros_like(drive); counts=np.zeros_like(drive)
        for _ in range(6):
            voltage=voltage*.7165313106+drive
            sp=voltage>=1.; counts+=sp; voltage-=sp
        # Fixed four-output readout. Price is observable distance cost, not terminal value.
        logits=.98*(counts+voltage)-22*price; logits-=logits.max(1)[:,None]
        p=np.exp(logits); p/=p.sum(1)[:,None]
        return .90*p+.10/K

    def reward(self,terminal,amount,net):
        hit=terminal>=0; idx=self.idx[hit]; types=terminal[hit]
        self.value[idx,types]+=.14*(amount[hit]-self.value[idx,types])
        delta=net-self.base; self.base+=.025*delta
        self.w+=.21*delta[:,None,None]*self.e
        self.w[:]=np.clip(self.w,.14,1.08)

    def event(self,material,action,p,terminal):
        # A causal pre-before-motor spike pair marks the selected synapse;
        # the expected population response supplies a local competition baseline.
        self.e*=np.exp(-.2/1.2); self.e[self.idx,material]-=p*.82
        self.e[self.idx,material,action]+=.82
        v=self.assoc[self.idx,material,action]*.90
        hit=terminal>=0; v[self.idx[hit],terminal[hit]]+=.10
        self.assoc[self.idx,material,action]=v

    def passive(self,devalued=None):
        # Equal isolated exposures, no motor event, no instrumental eligibility.
        self.e.fill(0)
        for _ in range(16):
            for kind,u in enumerate(UTILITY):
                actual=-.045 if kind==devalued else u
                self.value[:,kind]+=.14*(actual-self.value[:,kind])


def layout(g,n):
    # Port locations and local costs vary independently of the compatibility law.
    slots=np.argsort(g.random((n,K)),axis=1)
    price=g.uniform(.011,.025,(n,K))
    return slots,price


def choose(p,slots,u):
    physical=np.take_along_axis(p,slots,axis=1)
    j=(np.cumsum(physical,axis=1)<u[:,None]).sum(1).clip(0,K-1)
    return slots[np.arange(len(p)),j]


def operate(material,action,arm='full',cut=None):
    terminal=COMPAT[material,action]; new=np.where(terminal>=0,EMPTY,PRODUCT[action])
    shadow=new.copy()
    if cut is not None:
        src,op=cut; hit=(material==src)&(action==op)
        if arm=='blocked': new[hit]=EMPTY
        if arm=='sham': shadow[hit]=EMPTY
    return terminal,new,shadow


def train(seeds,cycles=700):
    # Four actions per process cycle; terminal output from step t is paid at t+1.
    b=Body(seeds); rngs=[np.random.default_rng([int(s),197]) for s in seeds]
    tapes=np.stack([g.random((cycles,12)) for g in rngs],axis=1)
    energy=np.full(b.n,.65); deaths=np.zeros(b.n,int)
    terminal=np.full(b.n,-1); amount=np.zeros(b.n); debit=np.zeros(b.n)
    for tape in tapes:
        material=np.full(b.n,EMPTY); slots=np.argsort(tape[:,:K],axis=1); price=.011+.014*tape[:,K:2*K]
        for t in range(4):
            b.reward(terminal,amount,amount-debit); energy=np.clip(energy+amount-debit,0,1)
            dead=energy<=0; deaths+=dead; energy[dead]=.65; b.e[dead]=0; material[dead]=EMPTY
            p=b.prob(material,price); action=choose(p,slots,tape[:,8+t]); term,new,_=operate(material,action)
            b.event(material,action,p,term); material=new
            terminal=term; amount=np.where(term>=0,UTILITY[term],0.); debit=price[b.idx,action]
    b.reward(terminal,amount,amount-debit); b.e.fill(0)
    return b,deaths
