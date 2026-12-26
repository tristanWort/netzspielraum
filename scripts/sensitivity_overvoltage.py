"""Test how model assumptions affect the base case overvoltage."""

import math

import pandapower as pp

from netzspielraum.grid import (
    apply_time_step,
    load_config,
    load_network,
    slice_profiles,
)

config = load_config("config/demo.yaml")
net, profiles = load_network(config["grid_code"])
week = slice_profiles(profiles, **config["window"])
start_step = config["window"]["start_step"]
steps = range(start_step, start_step + config["window"]["n_steps"])

print(net.bus.filter(like="vm_pu").drop_duplicates())
print(net.get("loadcases"))


def run_variant(slack_u_pu: float, sgen_cos_phi: float) -> None:
    """Run the week with a given slack voltage and underexcited generators."""
    net.ext_grid["vm_pu"] = slack_u_pu
    q_per_p = math.tan(math.acos(sgen_cos_phi))
    max_u_pu = []
    for step in steps:
        apply_time_step(net, week, step)
        net.sgen["q_mvar"] = -net.sgen.p_mw * q_per_p  # negative = absorbing
        pp.runpp(net)
        max_u_pu.append(net.res_bus.vm_pu.max())
    exceeded = sum(u_pu > config["limits"]["u_max_pu"] for u_pu in max_u_pu)
    print(slack_u_pu, sgen_cos_phi, round(max(max_u_pu), 4), exceeded)


print("slack_u_pu, sgen_cos_phi, max_u_pu, steps_above_limit")
for slack_u_pu, sgen_cos_phi in [(1.025, 1.0), (1.025, 0.95), (1.015, 1.0)]:
    run_variant(slack_u_pu, sgen_cos_phi)
