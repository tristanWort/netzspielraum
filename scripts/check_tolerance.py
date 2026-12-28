"""Check how much relative export capacity depends on the worsening tolerance."""

import pandas as pd

from netzspielraum.capacity import add_connection, find_capacity, set_connection_power
from netzspielraum.grid import apply_time_step, load_config, load_network
from netzspielraum.runner import find_latest_run
from netzspielraum.solver import solve_state

TOLERANCE_FACTORS = (0.0, 0.5, 1.0)  # multiples of the configured tolerance

run_dir = find_latest_run("results")
print("Run:", run_dir.name)
config = load_config("config/demo.yaml")
cos_phi = config["capacity"]["cos_phi"]
tolerance_u_pu = float(config["limits"]["worsening_tolerance_u_pu"])

for bus in config["capacity"]["connection_buses"]:
    table = pd.read_parquet(run_dir / f"capacity_bus_{bus}.parquet")
    selected = (table.direction == "export") & (table.baseline_status == "violated")
    net, profiles = load_network(config["grid_code"])
    connection = add_connection(net, bus)

    rows = []
    for step in table[selected].step:
        apply_time_step(net, profiles, step)
        set_connection_power(net, connection, "export", 0.0, cos_phi)
        baseline = solve_state(net)
        for factor in TOLERANCE_FACTORS:
            limits = config["limits"] | {
                "worsening_tolerance_u_pu": factor * tolerance_u_pu
            }
            result = find_capacity(
                net, connection, "export", baseline, config | {"limits": limits}
            )
            rejection = result.rejection
            element = "search_limit"
            if rejection is not None:
                element = (
                    f"{rejection.kind} {rejection.element_type} "
                    f"{rejection.element_index}"
                )
            rows.append(
                {
                    "factor": factor,
                    "capacity_mw": result.relative_capacity_mw,
                    "limited_by": element,
                }
            )

    checked = pd.DataFrame(rows)
    print(f"\n=== Bus {bus} ===")
    print(checked.groupby("factor").capacity_mw.describe().round(3))
    print(checked.groupby(["factor", "limited_by"]).size())
 