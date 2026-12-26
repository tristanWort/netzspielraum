"""Check the base case (without a new connection) for the configured week."""

from collections import Counter

from netzspielraum.grid import (
    apply_time_step,
    load_config,
    load_network,
    slice_profiles,
)
from netzspielraum.solver import check_limits

config = load_config("config/demo.yaml")
net, profiles = load_network(config["grid_code"])
week = slice_profiles(profiles, **config["window"])

start_step = config["window"]["start_step"]
print("First time stamp:", net.profiles["load"]["time"].iloc[start_step])

violations = Counter()
binding = Counter()
for step in range(start_step, start_step + config["window"]["n_steps"]):
    apply_time_step(net, week, step)
    result = check_limits(net, config["limits"])
    element = (result.kind, result.element_type, result.element_index)
    binding[element] += 1
    if not result.allowed:
        violations[element] += 1

print("Steps with violations:", sum(violations.values()))
print("Violations:", violations.most_common(5))
print("Most utilised elements:", binding.most_common(5))
