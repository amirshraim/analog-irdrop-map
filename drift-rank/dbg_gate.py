import torch, math
from transformers import AutoModelForCausalLM, AutoTokenizer
from aihwkit.nn import AnalogLinear
from aihwkit.simulator.configs import TorchInferenceRPUConfig
from aihwkit.inference import PCMLikeNoiseModel, GlobalDriftCompensation
torch.set_num_threads(1)
tok=AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B"); m=AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.float32).eval()
ids=tok(open("wt103_test.txt").read()[:20000],return_tensors="pt").input_ids[:,:256]
for name in ["model.layers.4.mlp.gate_proj","model.layers.4.mlp.up_proj"]:
    mod=m.get_submodule(name); acts={}
    h=mod.register_forward_hook(lambda md,i,o: acts.__setitem__("x",i[0][0].detach()))
    with torch.no_grad(): m(ids)
    h.remove(); X=acts["x"]; W=mod.weight.data; W=W.clamp(-2.5*W.std(),2.5*W.std()); Y=X@W.t()
    print(name, "x absmax", X.abs().max().item(), "x rms", X.pow(2).mean().sqrt().item(), "W absmax/std", (W.abs().max()/W.std()).item())
    for comp in (GlobalDriftCompensation(), None):
        r=TorchInferenceRPUConfig(); r.mapping.max_input_size=512; r.mapping.max_output_size=512; r.mapping.weight_scaling_omega=1.0
        r.forward.inp_res=1/254; r.forward.out_res=1/254; r.forward.out_noise=0.
        r.noise_model=PCMLikeNoiseModel(g_max=25.); r.drift_compensation=comp
        torch.manual_seed(17); al=AnalogLinear(W.shape[1],W.shape[0],bias=False,rpu_config=r); al.set_weights(W); al.eval(); al.program_analog_weights()
        for t in (20., 86400.):
            al.drift_analog_weights(t)
            with torch.no_grad(): Ya=al(X)
            s=((Ya*Y).sum()/(Y*Y).sum()).item()
            print("  GDC" if comp else "  noGDC", t, "rel err", round(((Ya-Y).norm()/Y.norm()).item(),3), "scale", round(s,3), "max|Ya|/max|Y|", round((Ya.abs().max()/Y.abs().max()).item(),2))
