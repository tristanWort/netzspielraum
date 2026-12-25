"""
Smoke test for simbench and pandapower. 
This script runs a simple power flow calculation on a simbench network and prints 
the voltage magnitudes at the buses, as well as the keys of the profiles dictionary.
"""
import pandapower as pp
import simbench as sb


net = sb.get_simbench_net("1-MV-rural--0-sw")
profiles = sb.get_absolute_values(net, profiles_instead_of_study_cases=True)

pp.runpp(net)
print(net.res_bus.vm_pu.describe())
print([key for key in profiles])
