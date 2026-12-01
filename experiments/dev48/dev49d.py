# Dev checks 1-3 for candidate 49: noisy read-back, range clipping, end-to-end GPT-2 perplexity.
import torch, json, math, sys, urllib.request
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from transformers.pytorch_utils import Conv1D
torch.set_num_threads(4)
tok=GPT2TokenizerFast.from_pretrained("gpt2"); model=GPT2LMHeadModel.from_pretrained("gpt2").eval()
txt=urllib.request.urlopen("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt").read().decode()
ids=tok(txt[:400000],return_tensors="pt").input_ids[0]
calib=ids[:4096].reshape(4,1024); test=ids[50000:50000+16*512].reshape(16,512)   # disjoint
names=[(n,m) for n,m in model.named_modules() if isinstance(m,Conv1D)]
W0={n:m.weight.data.clone() for n,m in names}
# calibration Hessians from the digital model (as GPTQ does)
H={}
def hk(n):
    def f(m,i,o):
        x=i[0].reshape(-1,i[0].shape[-1]).double(); H[n]=H.get(n,0)+x.T@x
    return f
hs=[m.register_forward_hook(hk(n)) for n,m in names]
with torch.no_grad():
    for b in range(4): model(calib[b:b+1])
for h in hs: h.remove()
def prog(W, Hm, sp, rb, feedback, clip, g):
    W=W.clone().double(); n=W.shape[0]; wmax=W.abs().amax(0); lim=clip*wmax
    Wr=torch.empty_like(W)
    if feedback:
        Hm=Hm.clone(); Hm+=1e-2*Hm.diag().mean()*torch.eye(n,dtype=torch.double)
        Hi=torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hm)),upper=True)
    for j in range(n):
        tgt=W[j].clamp(-lim,lim)
        if sp=='pcm':   # IBM measured PCM programming noise (aihwkit PCMLikeNoiseModel), single differential pair, gmax 25 uS
            gp=tgt.clamp(min=0)/wmax; gm=(-tgt).clamp(min=0)/wmax          # x = g/gmax in [0,1]
            sig=lambda x: SCALE*(0.26348+1.9650*x-1.1731*x*x)/25.0             # in units of gmax
            gp=(gp+sig(gp)*torch.randn(gp.shape,generator=g,dtype=torch.double)).clamp(min=0)
            gm=(gm+sig(gm)*torch.randn(gm.shape,generator=g,dtype=torch.double)).clamp(min=0)
            Wr[j]=(gp-gm)*wmax
        else:
            Wr[j]=tgt+sp*wmax*torch.randn(W.shape[1],generator=g,dtype=torch.double)
        if feedback:
            est=Wr[j]+rb*wmax*torch.randn(W.shape[1],generator=g,dtype=torch.double)   # noisy read-back
            e=(est-W[j])/Hi[j,j]
            W[j+1:]+=Hi[j,j+1:,None]*e[None,:]
    return Wr.float()
@torch.no_grad()
def ppl():
    nll=0;cnt=0
    for b in range(test.shape[0]):
        o=model(test[b:b+1],labels=test[b:b+1]); nll+=o.loss.item()*511; cnt+=511
    return math.exp(nll/cnt)
for n,m in names: m.weight.data=W0[n].clone()
pass #print(json.dumps(dict(cfg="digital",ppl=round(ppl(),3))),flush=True)
SCALE=1.0
cfgs=[]
old=[(0.02,0.0,False,9.0),(0.02,0.0,True,9.0),(0.02,0.01,True,9.0),(0.02,0.02,True,9.0),(0.02,0.0,True,1.0),(0.02,0.01,True,1.0),(0.04,0.0,False,9.0),(0.04,0.01,True,1.0)]
for n,m in names: m.weight.data=W0[n].clone()
print(json.dumps(dict(cfg='digital16',ppl=round(ppl(),3))),flush=True)
for SCALE,rb,fb in [(1,0,False),(1,0.01,True),(2,0,False),(2,0.01,True),(3,0,False),(3,0.01,True)]:
    sp='pcm'; clip=1.0
    ps=[]
    for s in range(3):
        g=torch.Generator().manual_seed(s)
        for n,m in names: m.weight.data=prog(W0[n],H[n],sp,rb,fb,clip,g)
        ps.append(ppl())
    print(json.dumps(dict(scale=SCALE,readback_noise=rb,feedback=fb,clip=clip,ppl=[round(p,3) for p in ps])),flush=True)
