import numpy as np
import math
from math import pi as pi
import matplotlib.pyplot as plt
import os

class sCurve_Params:
    def __init__(self, params):
        self.Pini = params['Pini']
        self.Pend = params['Pend']
        self.Amax = params['Amax']
        aavg = params['aavg']
        self.Vmax = params['Vmax']
        self.sampT = params['sampT']
        try:
            self.save_path = params['save_path']
            self.eff = params['eff']
        except:
            pass
        # Check if aavg is valid
        if np.any(aavg > 1) or np.any(aavg < 0.5):
            print("average of acceleration must within [0.5, 1]")
        else:
            self.Aavg = aavg * self.Amax

class Cmd:
    def __init__(self, cmd = {}):
        if cmd == {}:
            self.P = np.array([])
            self.V = np.array([])
            self.A = np.array([])
            self.J = np.array([])
        else:
            self.P = cmd['P']
            self.V = cmd['V']
            self.A = cmd['A']
            self.J = cmd['J']

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Union

@dataclass
class ScurveParams:
    """Typed container for 7-stage S-curve parameters."""
    Pini: Any
    Pend: Any
    Amax: Any
    Aavg: Any
    Vmax: Any
    sampT: float
    save_path: Optional[str] = None

def _pget(params: Union[ScurveParams, Mapping[str, Any], Any], key: str, default=None):
    """Get param from dataclass / dict / object with attributes."""
    if isinstance(params, Mapping):
        return params.get(key, default)
    return getattr(params, key, default)

def _as_1d_float(x) -> np.ndarray:
    arr = np.asarray(x, dtype=float).reshape(-1)
    return arr
def gen_Scurve(params, coordinate = "Joint"):
    # 7 stage Scurve
    # ============== Input ==============
    # params
    #   Pini   : Initial Position
    #   Pend   : Goal Position
    #   Amax   : (Axis, 1) Max (Linear/Angular) Acceleration
    #   Aavg   : (Axis, 1) Average (Linear/Angular) Acceleration ((1/2 ~ 1)*Amax)
    #   Vmax   : (Axis, 1) Max (Linear/Angular) Velocity
    #   sampT  : Time interval
    #   save_path : If save the Cmd to .txt

    # ============= Output ==============
    # Cmd
    #   P : (tf/sampT, Axis) Position Command
    #   V : (tf/sampT, Axis) Velocity Command
    #   A : (tf/sampT, Axis) Acceration Command
    #   J : (tf/sampT, Axis) Jerk Command

    # Parameters
    Pini    = params.Pini
    Pend    = params.Pend
    Aavg    = params.Aavg
    Amax    = params.Amax
    Vmax    = params.Vmax
    sampT   = params.sampT
    if_Save = False

    Axis = len(Pini)
    S    = abs(Pend - Pini)

    Ta = np.zeros([Axis, 1])
    Tb = np.zeros([Axis, 1])
    Tc = np.zeros([Axis, 1])
    Ts = np.zeros([Axis, 1])

    # Check if the command is to save
    command_save_path = _pget(params, 'save_path', None)
    if_Save = command_save_path is not None

    for i in range(Axis):
        if S[i] < (Vmax[i] ** 2 / Aavg[i]) and S[i] != 0:
            Vmax[i] = math.sqrt(S[i] * Aavg[i])
        # Time Interval Length
        Ta[i] = Vmax[i] / Aavg[i]
        Tb[i] = 2 * Vmax[i] / Amax[i] - Ta[i]
        Tc[i] = (Ta[i] - Tb[i]) / 2
        Ts[i] = (S[i] - Vmax[i] * Ta[i]) / Vmax[i]

    t_idx = np.argmax(2 * Ta + Ts)

    # Time node
    t1 = Tc[t_idx]
    t2 = Tc[t_idx] + Tb[t_idx]
    t3 = Ta[t_idx]
    t4 = Ta[t_idx] + Ts[t_idx]
    t5 = Ta[t_idx] + Ts[t_idx] + Tc[t_idx]
    t6 = Ta[t_idx] + Ts[t_idx] + Tc[t_idx] + Tb[t_idx]
    t7 = Ta[t_idx] + Ts[t_idx] + Ta[t_idx]
    
    t_vals = np.arange(0, t7[0], sampT)
    num_points = len(t_vals)

    PCmd = np.zeros((num_points, Axis))
    VCmd = np.zeros((num_points, Axis))
    ACmd = np.zeros((num_points, Axis))
    JCmd = np.zeros((num_points, Axis))

    # check Axis to determine Jerk of each joint
    if Axis == 1:
        Jerk = Amax * np.sign(Pend - Pini) / Tc
    else:
        Jerk = (Pend - Pini) / (1/6 * t1 ** 3 + 1/6 * t2 ** 3 + 1/3 * t3 ** 3 + 1/6 * t4 ** 3 - 1/6 * t5 ** 3 - 1/6 * t6 ** 3
                    - 1/2 * t1 * t3 ** 2 - 1/2 * t2 * t3 ** 2 + t7 * (-1/2 * t1 ** 2 - 1/2 * t2 ** 2 - 1/2 * t3 ** 2 - 1/2 * t4 ** 2
                    + 1/2 * t5 ** 2 + 1/2 * t6 ** 2 + t1 * t3 + t2 * t3) + 1/2 * t7 ** 2 * (t4 - t5 - t6) + 1/6 * t7 ** 3)

    # Generate Scurve
    t = 0
    for i in range(num_points):
        if t < t1:
            JCmd[i, :] = Jerk
            ACmd[i, :] = Jerk * t
            VCmd[i, :] = Jerk * (1/2 * t ** 2)
            PCmd[i, :] = Pini + Jerk * (1/6 * t ** 3)
        elif t1 <= t < t2:
            JCmd[i, :] = 0
            ACmd[i, :] = Jerk * t1
            VCmd[i, :] = Jerk * (-1/2 * t1 ** 2 + t1 * t)
            PCmd[i, :] = Pini + Jerk * (1/6 * t1 ** 3 - 1/2 * t1 ** 2 * t + 1/2 * t1 * t ** 2)
        elif t2 <= t < t3:
            JCmd[i, :] = -Jerk
            ACmd[i, :] = Jerk * (-t + t1 + t2)
            VCmd[i, :] = Jerk * (-1/2 * t1 ** 2 - 1/2 * t2 ** 2 + t1 * t + t2 * t - 1/2 * t ** 2)
            PCmd[i, :] = Pini + Jerk * (1/6 * t1 ** 3 + 1/6 * t2 ** 3 + (-1/2 * t1 ** 2 - 1/2 * t2 ** 2) * t
                                + 1/2 * (t1 + t2) * t ** 2 + (-1/6) * t ** 3)
        elif t3 <= t < t4:
            JCmd[i, :] = 0
            ACmd[i, :] = 0
            VCmd[i, :] = Jerk * (-1/2 * t1 ** 2 - 1/2 * t2 ** 2 - 1/2 * t3 ** 2 + t1 * t3 + t2 * t3)
            PCmd[i, :] = Pini + Jerk * (1/6 * t1 ** 3 + 1/6 * t2 ** 3 + 1/3 * t3 ** 3 - 1/2 * t1 * t3 ** 2 - 1/2 * t2 * t3 ** 2
                                + (-1/2 * t1 ** 2 - 1/2 * t2 ** 2 - 1/2 * t3 ** 2 + t1 * t3 + t2 * t3) * t)
        elif t4 <= t < t5:
            JCmd[i, :] = -Jerk
            ACmd[i, :] = Jerk * (-t + t4)
            VCmd[i, :] = Jerk * (-1/2 * t1 ** 2 - 1/2 * t2 ** 2 - 1/2 * t3 ** 2 - 1/2 * t4 ** 2 + t1 * t3 + t2 * t3 + t4 * t - 1/2 * t ** 2)
            PCmd[i, :] = Pini + Jerk * (1/6 * t1 ** 3 + 1/6 * t2 ** 3 + 1/3 * t3 ** 3 + 1/6 * t4 ** 3 - 1/2 * t1 * t3 ** 2 - 1/2 * t2 * t3 ** 2
                                + (-1/2 * t1 ** 2 - 1/2 * t2 ** 2 - 1/2 * t3 ** 2 - 1/2 * t4 ** 2 + t1 * t3 + t2 * t3) * t
                                + 1/2 * t4 * t ** 2 - 1/6 * t ** 3)
        elif t5 <= t < t6:
            JCmd[i, :] = 0
            ACmd[i, :] = Jerk * (t4 - t5)
            VCmd[i, :] = Jerk * (-1/2 * t1 ** 2 - 1/2 * t2 ** 2 - 1/2 * t3 ** 2 - 1/2 * t4 ** 2 + 1/2 * t5 ** 2 + t1 * t3 + t2 * t3 + t4 * t - t5 * t)
            PCmd[i, :] = Pini + Jerk * (1/6 * t1 ** 3 + 1/6 * t2 ** 3 + 1/3 * t3 ** 3 + 1/6 * t4 ** 3 - 1/6 * t5 ** 3 - 1/2 * t1 * t3 ** 2 - 1/2 * t2 * t3 ** 2
                                + (-1/2 * t1 ** 2 - 1/2 * t2 ** 2 - 1/2 * t3 ** 2 - 1/2 * t4 ** 2 + 1/2 * t5 ** 2 + t1 * t3 + t2 * t3) * t
                                + 1/2 * (t4 - t5) * t ** 2)
        elif t6 <= t <= t7:
            JCmd[i, :] = Jerk
            ACmd[i, :] = Jerk * (t + t4 - t5 - t6)
            VCmd[i, :] = Jerk * (-1/2 * t1 ** 2 - 1/2 * t2 ** 2 - 1/2 * t3 ** 2 - 1/2 * t4 ** 2 + 1/2 * t5 ** 2 + 1/2 * t6 ** 2
                                + t1 * t3 + t2 * t3 + t4 * t - t5 * t - t6 * t + 1/2 * t ** 2)
            PCmd[i, :] = Pini + Jerk * (1/6 * t1 ** 3 + 1/6 * t2 ** 3 + 1/3 * t3 ** 3 + 1/6 * t4 ** 3 - 1/6 * t5 ** 3 - 1/6 * t6 ** 3
                                - 1/2 * t1 * t3 ** 2 - 1/2 * t2 * t3 ** 2 + (-1/2 * t1 ** 2 - 1/2 * t2 ** 2 - 1/2 * t3 ** 2
                                - 1/2 * t4 ** 2 + 1/2 * t5 ** 2 + 1/2 * t6 ** 2 + t1 * t3 + t2 * t3) * t
                                + 1/2 * (t4 - t5 - t6) * t ** 2 + 1/6 * t ** 3)
        t += sampT

    cmd = {
        'P': PCmd,
        'V': VCmd,
        'A': ACmd,
        'J': JCmd
    }
    
    Trajectory = []
    Trajectory.append(Cmd(cmd))
    if if_Save:
        filename = command_save_path
        with open(filename, 'w') as file:
            for j in range(len(Trajectory)):
                for i in range(num_points-2):
                    row = np.concatenate((Trajectory[j].P[i, :], Trajectory[j].V[i, :], Trajectory[j].A[i, :]))
                    row_str = ' '.join(map(str, row))
                    file.write(row_str + '\n')

    return Trajectory

    
def plotCmd(Cmd, params):
    # Plot the commands
    time_vals = np.arange(0, Cmd.P.shape[0]) * params.sampT
    Axis = Cmd.P.shape[1]

    # Position commands
    plt.figure(figsize=(10, 6))
    for axis in range(Axis):
        plt.plot(time_vals, Cmd.P[:, axis], label=f'Axis {axis + 1}')
    plt.xlabel('Time (s)')
    plt.ylabel('Position')
    plt.legend()
    plt.title('Position Command')
    plt.show()

    # Velocity commands
    plt.figure(figsize=(10, 6))
    for axis in range(Axis):
        plt.plot(time_vals, Cmd.V[:, axis], label=f'Axis {axis + 1}')
    plt.xlabel('Time (s)')
    plt.ylabel('Velocity')
    plt.legend()
    plt.title('Velocity Command')
    plt.show()

    # Acceleration commands
    plt.figure(figsize=(10, 6))
    for axis in range(Axis):
        plt.plot(time_vals, Cmd.A[:, axis], label=f'Axis {axis + 1}')
    plt.xlabel('Time (s)')
    plt.ylabel('Acceleration')
    plt.legend()
    plt.title('Acceleration Command')
    plt.show()

    # Jerk commands
    plt.figure(figsize=(10, 6))
    for axis in range(Axis):
        plt.plot(time_vals, Cmd.J[:, axis], label=f'Axis {axis + 1}')
    plt.xlabel('Time (s)')
    plt.ylabel('Jerk')
    plt.legend()
    plt.show()

def central_difference(data, h, order=2):
    if order < 2 or order > 5:
        raise ValueError("Order must be between 2 and 5 for central difference.")
    
    pad_width = [(1, 1)] + [(0, 0)] * (data.ndim - 1)

    if order == 2:
        d_data  = (data[2:, :] - data[:-2, :]) / (2 * h)
        dd_data = (data[2:, :] - 2 * data[1:-1, :] + data[:-2, :]) / (h ** 2)
    elif order == 3:
        d_data  = (-data[2:, :] + 4 * data[1:-1, :] - 3 * data[:-2, :]) / (2 * h)
        dd_data = (-data[2:, :] + 2 * data[1:-1, :] - data[:-2, :]) / h ** 2
    elif order == 4:
        d_data  = (-data[3:, :] + 9 * data[2:-1, :] - 45 * data[1:-2, :] + 45 * data[:-3, :]) / (60 * h)
        dd_data = (-data[3:, :] + 12 * data[2:-1, :] - 39 * data[1:-2, :] + 28 * data[:-3, :]) / (6 * h ** 2)
    elif order == 5:
        d_data  = (3 * data[2:, :] - 16 * data[1:-1, :] + 36 * data[:-2, :]) / (12 * h)
        dd_data = (-data[3:, :] + 12 * data[2:-1, :] - 39 * data[1:-2, :] + 28 * data[:-3, :]) / (6 * h ** 2)
    
    d_data = np.pad(d_data, pad_width, mode='constant')
    dd_data = np.pad(dd_data, pad_width, mode='constant')
    
    return d_data, dd_data

def difference(data, time_step):
    d_data = (data[1:, :] - data[:-1, :]) / time_step
    dd_data = (d_data[1:, :] - d_data[:-1, :]) / time_step
    return d_data, dd_data


if __name__ == '__main__':
    params = {
        'Pini'      : np.array([ 0.6, -0.1, 0.245]),
        'Pend'      : np.array([ 0.6,  0.1, 0.245]),
        'Amax'      : np.array([ 1.0,  1.0, 1.0]),
        'aavg'      : np.array([ 0.6,  0.7, 0.7]),
        'Vmax'      : np.array([ 0.5,  0.5,  0.5]),
        'sampT'     : 0.008,
        'save_path' : '../data/input/command.txt.',
        'eff'       : np.array([0, pi, pi])
    }

    c_Param = sCurve_Params(params)
    command = gen_Scurve(c_Param, "Cartesian2Joint")

    # j_Cmd_cen_diff, j_Cmd_cen_ddiff = central_difference(j_Cmd.P[:, :, 0])
    # j_Cmd_diff, j_Cmd_ddiff = difference(j_Cmd.P[:, :, 0])

    # plotCmd(c_Cmd, c_Param)

