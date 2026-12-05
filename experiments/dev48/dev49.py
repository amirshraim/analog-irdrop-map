# Dev check, candidate 49: how much does activation-aware (GPTQ-style) error feedback during
# programming cut the layer-output error, vs independent per-device programming?
import torch, json, math
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from transformers.pytorch_utils import Conv1D
torch.set_num_threads(4); torch.manual_seed(0)
tok=GPT2TokenizerFast.from_pretrained("gpt2"); model=GPT2LMHeadModel.from_pretrained("gpt2").eval()
text=open('/dev/stdin').read() if False else None
import urllib.request
txt=urllib.request.urlopen("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt").read().decode()[:60000]
ids=tok(txt,return_tensors="pt").input_ids[:, :8192].reshape(8,1024)
acts={}
names=[(n,m) for n,m in model.named_modules() if isinstance(m,Conv1D)]
pick=[n for n,_ in names if any(n.startswith(f"transformer.h.{i}.") for i in (0,5,11))]
def hook(n):
    def f(m,i,o): acts.setdefault(n,[]).append(i[0].reshape(-1,i[0].shape[-1]).double())
    return f
hs=[m.register_forward_hook(hook(n)) for n,m in names if n in pick]
with torch.no_grad():
    for b in range(4): model(ids[b:b+1])        # calibration
for h in hs: h.remove()
def hadamard(n):
    H=torch.tensor([[1.]],dtype=torch.double)
    while H.shape[0]<n: H=torch.cat([torch.cat([H,H],1),torch.cat([H,-H],1)],0)
    return H/math.sqrt(H.shape[0])
def prog(W, Xc, sigma, feedback, g):
    # W: (in,out) as in Conv1D; devices programmed input-row by input-row (one wordline at a time)
    W=W.clone().double(); n=W.shape[0]; wmax=W.abs().amax(0,keepdim=True)
    Wr=torch.empty_like(W)
    if feedback:
        Hm=Xc.T@Xc/Xc.shape[0]; Hm+=1e-2*Hm.diag().mean()*torch.eye(n,dtype=torch.double)
        Hi=torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hm)),upper=True)
    for j in range(n):
        Wr[j]=W[j]+sigma*wmax[0]*torch.randn(W.shape[1],generator=g,dtype=torch.double)
        if feedback:
            e=(Wr[j]-W[j])/Hi[j,j]
            W[j+1:]+=Hi[j,j+1:,None]*e[None,:]  # GPTQ: W -= (w-q)/d * Hinv
    return Wr
res=[]
for n,m in names:
    if n not in pick: continue
    W0=m.weight.data.double(); X=torch.cat(acts[n]); Xc=X[:2048]; Xt=X[2048:4096]
    for rot in (False,True):
        Wt,Xa,Xb=W0,Xc,Xt
        if rot:
            Q,_=torch.linalg.qr(torch.randn(W0.shape[0],W0.shape[0],generator=torch.Generator().manual_seed(7),dtype=torch.double))
            Wt=Q.T@W0; Xa=Xc@Q; Xb=Xt@Q
        for sigma in (0.02,):
            out={}
            for fb in (False,True):
                errs=[]
                for s in range(3):
                    Wr=prog(Wt,Xa,sigma,fb,torch.Generator().manual_seed(s))
                    errs.append(((Xb@(Wr-Wt)).pow(2).mean()/(Xb@Wt).pow(2).mean()).item())
                out[fb]=sum(errs)/len(errs)
            r=dict(layer=n,shape=list(W0.shape),rot=rot,sigma=sigma,rel_out_err_naive=round(out[False],5),rel_out_err_feedback=round(out[True],5),reduction=round(out[False]/out[True],2))
            print(json.dumps(r),flush=True)
