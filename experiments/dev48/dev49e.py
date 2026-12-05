exec(open('dev49d.py').read().split("@torch.no_grad()\ndef ppl")[0])
import torch, json, math
import torch.nn.functional as F
for n,m in names: m.weight.data=W0[n].clone()
with torch.no_grad(): REF=[F.log_softmax(model(test[b:b+1]).logits[0].double(),-1) for b in range(test.shape[0])]
@torch.no_grad()
def metrics():
    kl=0; nll=0; agree=0; cnt=0
    for b in range(test.shape[0]):
        lp=F.log_softmax(model(test[b:b+1]).logits[0].double(),-1)
        kl+=(REF[b].exp()*(REF[b]-lp)).sum().item()
        nll+=-lp[:-1].gather(1,test[b,1:,None]).sum().item(); agree+=(lp.argmax(-1)==REF[b].argmax(-1)).sum().item(); cnt+=lp.shape[0]
    return kl/cnt, math.exp(nll/(cnt-test.shape[0])), agree/cnt
for SC in (1,2):
    globals()['SCALE']=SC
    for fb,rb in ((False,0),(True,0),(True,0.01)):
        out=[]
        for s in range(3):
            g=torch.Generator().manual_seed(s)
            for n,m in names: m.weight.data=prog(W0[n],H[n],'pcm',rb,fb,1.0,g)
            out.append(metrics())
        print(json.dumps(dict(scale=SC,feedback=fb,readback=rb,KL=[round(o[0],4) for o in out],ppl=[round(o[1],1) for o in out],top1_agree=[round(o[2],3) for o in out])),flush=True)
