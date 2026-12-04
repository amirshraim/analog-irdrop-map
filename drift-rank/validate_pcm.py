"""V2: check the aihwkit PCM pipeline against its published equations (fits to measured PCM data,
Nandakumar ICECS 2019 / Joshi Nat. Commun. 2020) and check that GDC removes the mean drift."""
import torch, math, json
from aihwkit.inference import PCMLikeNoiseModel, GlobalDriftCompensation
from aihwkit.nn import AnalogLinear
from aihwkit.simulator.configs import TorchInferenceRPUConfig
torch.manual_seed(0); torch.set_num_threads(1)
nm = PCMLikeNoiseModel(g_max=25.0); N = 200_000; out = {}
for g0 in (2.5, 5.0, 10.0, 17.5, 25.0):
    g = torch.full((N,), g0)
    gp = nm.apply_programming_noise_to_conductance(g)
    x = g0 / 25.0; sig_eq = max(0.26348 + 1.965 * x - 1.1731 * x * x, 0)   # muS, Nandakumar 2019 fit
    nu = nm.generate_drift_coefficients(g)
    gl = math.log(max(g0 / 25.0, 1e-3)) if False else math.log(g0 / 25.0)
    nu_mu_eq = min(max(-0.0155 * gl + 0.0244, 0.049), 0.1)
    t = 86400.0; gd = nm.apply_drift_noise_to_conductance(gp, nu, t)
    ratio_med = (gd / gp).median().item()
    out[g0] = {"prog_sigma": round((gp - g).std().item(), 4), "prog_sigma_eq": round(sig_eq, 4),
               "nu_mean": round(nu.mean().item(), 4), "nu_mean_eq": round(nu_mu_eq, 4),
               "median_G(1d)/G(prog)": round(ratio_med, 4), "eq": round((t / 20.0) ** (-nu_mu_eq), 4)}
    print(g0, out[g0])
# GDC at tile level: output scale after 1 month with and without compensation
W = torch.randn(512, 512) * 0.02; X = torch.randn(256, 512)
for comp in (None, GlobalDriftCompensation()):
    r = TorchInferenceRPUConfig(); r.forward.is_perfect = True; r.drift_compensation = comp
    al = AnalogLinear(512, 512, bias=False, rpu_config=r); al.set_weights(W); al.eval(); al.program_analog_weights()
    al.drift_analog_weights(30 * 86400.0)
    with torch.no_grad(): Y = al(X); Y0 = X @ W.t()
    s = ((Y * Y0).sum() / (Y0 * Y0).sum()).item()
    out["gdc" if comp else "nogdc"] = round(s, 4); print("GDC" if comp else "no GDC", "output scale at 1 month:", round(s, 4))
json.dump(out, open("res_validate_pcm.json", "w"), indent=1)
