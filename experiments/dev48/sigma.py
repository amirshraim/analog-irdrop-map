# Q1: size of run-to-run logit noise on one chip, with the context fixed (teacher forcing on the digital sequence)
import torch, json
exec(open('dev48.py').read().split("prompts = [")[0])
prompts=["The capital of France is","In 1905, Albert Einstein published","The bank approved the loan because","Neural networks are trained by"]
@torch.no_grad()
def logits_full(ids): return model(ids).logits[0]
for sp,sr in [(0.0,0.001),(0.0,0.002),(0.0,0.005),(0.02,0.005)]:
    program_chip(sp,1); out=[]
    for i,p in enumerate(prompts):
        ids=tok(p+" the result of a long process of",return_tensors="pt").input_ids
        Ls=[]
        for r in range(6):
            STATE["sr"]=sr; STATE["gen"]=torch.Generator().manual_seed(1000*i+r); Ls.append(logits_full(ids))
        L=torch.stack(Ls)                     # runs x pos x vocab
        # noise of the top-2 gap per position
        mean=L.mean(0); top=mean.topk(2,dim=-1).indices
        gap=(L.gather(2,top[None,:,0:1].expand(6,-1,1))-L.gather(2,top[None,:,1:2].expand(6,-1,1))).squeeze(-1)
        out.append(gap.std(0).median().item())
    print(json.dumps(dict(sp=sp,sr=sr,median_std_of_top2_gap=round(sum(out)/len(out),3))),flush=True)
