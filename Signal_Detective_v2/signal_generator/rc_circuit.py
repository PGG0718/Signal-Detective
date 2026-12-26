"""RC circuit theoretical signals."""
import numpy as np

def rc_charging(time, resistance, capacitance, input_voltage=1.0, initial_voltage=0.0):
    _validate_rc(resistance,capacitance)
    t=np.asarray(time,dtype=float); tau=resistance*capacitance
    return input_voltage+(initial_voltage-input_voltage)*np.exp(-np.maximum(t,0)/tau)

def rc_discharging(time, resistance, capacitance, initial_voltage=1.0, final_voltage=0.0):
    _validate_rc(resistance,capacitance)
    t=np.asarray(time,dtype=float); tau=resistance*capacitance
    return final_voltage+(initial_voltage-final_voltage)*np.exp(-np.maximum(t,0)/tau)

def _validate_rc(r,c):
    if not np.isfinite(r) or not np.isfinite(c) or r<=0 or c<=0: raise ValueError("Resistance and capacitance must be finite and positive.")

def generate_rc_reference(time, mode="charging", resistance=1000.0, capacitance=1e-3, input_voltage=1.0, initial_voltage=0.0, final_voltage=0.0):
    if mode=="charging": return rc_charging(time,resistance,capacitance,input_voltage,initial_voltage)
    if mode=="discharging": return rc_discharging(time,resistance,capacitance,initial_voltage,final_voltage)
    raise ValueError("mode must be 'charging' or 'discharging'.")
