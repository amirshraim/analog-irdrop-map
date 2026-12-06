"""
Experiment 10, part C (EXPLORATORY, added after the results): why do the two simulators disagree?
Same single crossbar, same conductances, same inputs, same r: compare the output error caused by
IR drop in (a) our exact Kirchhoff solver (ngspice-validated, cim.nonideal.ir_drop_matrix) and
(b) aihwkit 1.2.0's ir_drop model (IOParameters.ir_drop = 1, ir_drop_g_ratio = 1/r), with every
other aihwkit non-ideality switched off (no noise, no quantisation, no bound/noise management).
Error = ||y_nonideal - y_ideal|| / ||y_ideal|| over 200 random non-negative inputs.
Run:  python -m experiments.exp10_irmodel_check   -> results/exp10_irmodel_check.json
"""
import json
from pathlib import Path
import numpy as np
import torch
from cim.irfast import ir_drop_matrix_fast

OUT = Path(__file__).resolve().parent.parent / "results"


def aihwkit_out(G, x, r):
    from aihwkit.nn import AnalogLinear
    from aihwkit.simulator.configs import InferenceRPUConfig
    from aihwkit.simulator.parameters.enums import BoundManagementType, NoiseManagementType, WeightNoiseType
    c = InferenceRPUConfig()
    f = c.forward
    f.inp_res = f.out_res = -1
    f.out_noise = 0.0
    f.w_noise = 0.0
    f.w_noise_type = WeightNoiseType.NONE
    f.inp_bound = f.out_bound = 1e6
    f.bound_management = BoundManagementType.NONE
    f.noise_management = NoiseManagementType.NONE
    f.ir_drop = 1.0 if r > 0 else 0.0
    f.ir_drop_g_ratio = 1.0 / r if r > 0 else 1e9
    c.mapping.max_input_size = 0
    c.mapping.max_output_size = 0
    c.mapping.weight_scaling_omega = 0.0
    c.pre_post.input_range.enable = False
    N, M = G.shape
    lay = AnalogLinear(N, M, bias=False, rpu_config=c)
    lay.set_weights(torch.tensor(G.T, dtype=torch.float32))   # weights in units of g_max
    lay.eval()
    with torch.no_grad():
        return lay(torch.tensor(x, dtype=torch.float32)).double().numpy()


def main():
    rng = np.random.default_rng(0)
    res = {}
    for N, M in ((144, 16), (576, 64)):
        G = rng.random((N, M)) * 0.5             # mean conductance 0.25 g_max
        x = rng.random((200, N))                 # inputs in [0, 1] (full-scale voltage = 1)
        y0 = x @ G
        for r in (0.0, 7.5e-5, 7.5e-4, 2e-3):
            ya = aihwkit_out(G, x, r)
            yo = x @ ir_drop_matrix_fast(G, r) if r > 0 else y0
            ea = float(np.linalg.norm(ya - y0) / np.linalg.norm(y0))
            eo = float(np.linalg.norm(yo - y0) / np.linalg.norm(y0))
            res[f"{N}x{M}, r {r:g}"] = {"aihwkit": ea, "ours_exact": eo}
            print(f"{N}x{M} r={r:g}: relative output error  aihwkit {ea:.4f}   ours (exact KCL) {eo:.4f}")
    (OUT / "exp10_irmodel_check.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
