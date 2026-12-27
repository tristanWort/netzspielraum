"""Measure where the time of one limit check goes."""

import time

import pandapower as pp

from netzspielraum.grid import apply_time_step, load_config, load_network
from netzspielraum.solver import solve_state

N_RUNS = 100

config = load_config("config/demo.yaml")
net, profiles = load_network(config["grid_code"])
apply_time_step(net, profiles, config["window"]["start_step"])
pp.runpp(net)


def benchmark(label, run):
    """Time a function while the load changes between the runs."""
    base_p_mw = net.load.p_mw.iloc[0]
    started = time.perf_counter()
    for i in range(N_RUNS):
        net.load.loc[net.load.index[0], "p_mw"] = base_p_mw + 0.01 * i
        run()
    ms = (time.perf_counter() - started) / N_RUNS * 1000
    net.load.loc[net.load.index[0], "p_mw"] = base_p_mw
    print(f"{label:28s} {ms:7.1f} ms, max u = {net.res_bus.vm_pu.max():.6f} pu")


benchmark("runpp default", lambda: pp.runpp(net))
benchmark("runpp init=results", lambda: pp.runpp(net, init="results"))
benchmark(
    "runpp recycle",
    lambda: pp.runpp(net, recycle={"bus_pq": True, "trafo": False, "gen": False}),
)
benchmark("solve_state (incl. runpp)", lambda: solve_state(net))
