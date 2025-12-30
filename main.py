import numpy as np
import time
import os

from utils.gen_Trajectory import *
from utils.DMP.DMP import *
from utils.data_visualizing import *

from scipy.signal import butter, filtfilt

from utils.math import euler_to_rot

def butter_lowpass_filter(data, cutoff=5, fs=100, order=4):
    nyquist = 0.5 * fs  # Nyquist frequency
    normal_cutoff = cutoff / nyquist  # Normalize cutoff frequency
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return filtfilt(b, a, data, axis=0)
def make_obstacle(type_, center, bx, safe_dis=1.0, **kwargs):
    """Factory to reduce repeated obstacle/robot field assignments (data clumps)."""
    ob = Obstacle()
    ob.type = type_
    c = np.asarray(center, dtype=float).reshape(3,)
    ob.center_x, ob.center_y, ob.center_z = c.tolist()
    ob.center = c
    ob.safe_dis = float(safe_dis)
    ob.bx = np.asarray(bx, dtype=float)
    for k, v in kwargs.items():
        setattr(ob, k, v)
    return ob


def obstacle_setting():
    """Create all obstacle envelopes.

    Refactor target:
    - Long method / duplicated setup patterns in obstacle_setting()
    - Data clumps: center_x/center_y/center_z/radius/length/bx used together.
    """
    return [
        make_obstacle(
            "Bowl",
            center=[0.35, 0.0, 0.063],
            bx=[0.0, 0.0, 1.0],
            safe_dis=1.0,
            U=np.eye(3) * (1 / 0.078),  # U = I/R
            Q=np.eye(3),
        ),
        make_obstacle(
            "Cylinder",
            center=[0.55, 0.0, 0.04],
            bx=[0.0, 0.0, 1.0],
            safe_dis=1.0,
            radius=0.0625,
            length=0.08,
        ),
        make_obstacle(
            "Cup",
            center=[0.5, -0.15, 0.088],
            bx=[0.0, 0.0, 1.0],
            safe_dis=1.0,
            radius_max=0.052,
            radius_min=0.034,
            length=0.176,
        ),
    ]

def robot_setting(dmp):
    """Create all robot envelopes.

    Refactor target:
    - Long method / duplicated setup patterns in robot_setting() 
    - Data clumps: center_x/center_y/center_z/radius/length/bx used together.
    """
    # ---- robots ----
    p0 = [dmp.y_demo[0, 0], dmp.y_demo[1, 0], dmp.y_demo[2, 0]]

    robot_envelopes = []

    robot_envelopes.append(
        make_obstacle(
            "Semi_Capsule",
            center=p0,
            bx=[1.0, 0.0, 0.0],  # 0 0 1 代表無膠囊體的那邊指向正Z
            ini_Rot=euler_to_rot(0.0, -np.pi / 2, 0.0),
            center_bias=np.array([0.0, 0.0, -0.026]),
            radius=0.04,  # 0.03
            length=0.125,  # 0.05 0.08 0.135
            obs=1,
        )
    )

    robot_envelopes.append(
        make_obstacle(
            "Cylinder",
            center=p0,
            bx=[1.0, 0.0, 0.0],
            ini_Rot=euler_to_rot(np.pi / 2, 0.0, 0.0),
            center_bias=np.array([0.0, 0.0, -0.1]),
            radius=0.07,  # 0.03
            length=0.07,  # 0.08 0.135
            ori_type=True,
            obs=2,
        )
    )

    dmp.robot_envelopes = robot_envelopes
    return dmp
def dmp_init():
    dmp = DMP(alpha_y=20, state_dim=y_demo.shape[0] * 2, u_dim=y_demo.shape[0], n_bfs=100, dt_dmp=1.0 / y_demo.shape[1])

    # ---- DMP params (kept identical to the original logic) ----
    alpha_y = 8  # 20
    beta_y = alpha_y / 4
    alpha_x = alpha_y / 3
    dmp.alpha_y = np.ones(dmp.n_dmps) * alpha_y
    dmp.beta_y = np.ones(dmp.n_dmps) * beta_y
    dmp.alpha_x = alpha_x

    dmp.learning(y_demo, dy_demo, ddy_demo, plot=False)

    # ---- flags ----
    dmp.use_tau_tuning = False
    dmp.use_coupling = False if (dmp.use_tau_tuning) else True
    dmp.method = 'CBF'
    dmp.use_CLF = False
    dmp.use_CBF = True if (dmp.method == 'CBF') else False
    dmp.cbf_clf_params.cbf_rate = 100.0
    dmp.use_input_bound = False
    dmp.use_slack = False
    return dmp

def build_record(dmp, y_reproduce, dy_reproduce, ddy_reproduce, method_name='Method 3'):
    """Create a State_Record from the current run (split out of dmp_cbf)."""
    record = State_Record()
    record.method = method_name

    # demo
    record.y_demo = y_demo.T
    record.dy_demo = dy_demo.T
    record.ddy_demo = ddy_demo.T

    # reproduce
    record.y_reproduce = y_reproduce
    record.dy_reproduce = dy_reproduce
    record.ddy_reproduce = ddy_reproduce

    # orientation and CBF internals (kept identical to original usage)
    record.ori_reproduce = dmp.ori_reproduce
    record.dori_reproduce = dmp.dori_reproduce
    record.bx_reproduce = dmp.bx_reproduce
    record.taus = dmp.taus
    record.Vs = dmp.Vs
    record.robot_envelopes = dmp.robot_envelopes
    record.obstacle_envelopes = dmp.obstacle_envelopes
    record.Bs = dmp.Bs
    record.dBs = dmp.dBs
    record.coupling_terms = dmp.coupling_terms
    return record


def save_record_to_txt(record, save_dir="./simulation_result/"):
    # 建立資料夾
    os.makedirs(save_dir, exist_ok=True)

    # y_reproduce
    np.savetxt(os.path.join(save_dir, "y_reproduce.txt"), record.y_reproduce,
               fmt="%.6f", delimiter="\t")

    # y_demo 
    np.savetxt(os.path.join(save_dir, "y_demo.txt"), record.y_demo,
               fmt="%.6f", delimiter="\t")

    # ori_reproduce
    np.savetxt(os.path.join(save_dir, "ori_reproduce.txt"), record.ori_reproduce,
               fmt="%.6f", delimiter="\t")

    print(f"Saved txt files to {save_dir}")

def dmp_cbf():
    dmp_ini = dmp_init()
    dmp = robot_setting(dmp_ini)
    dmp.obstacle_envelopes = obstacle_setting()

    dmp.DCOL_ini_sol_list = [[0.0]*6]*((len(dmp.robot_envelopes) - 1) * len(dmp.obstacle_envelopes) + len(dmp.obstacle_envelopes))

    y_reproduce, dy_reproduce, ddy_reproduce = dmp.reproduce(tau=1.0)

    record = build_record(dmp, y_reproduce, dy_reproduce, ddy_reproduce, method_name='Method 3')

    # print("initail center : ", dmp.robot_envelopes[0].centers[0])
    # print("center : ", len(dmp.robot_envelopes[0].centers))

    # print("prientation : ", dmp.robot_envelopes[0].orientations)
    plt.figure(1)
    plt.plot(record.ori_reproduce[:, 0], label="orientation x")
    plt.plot(record.ori_reproduce[:, 1], label="orientation y")
    plt.plot(record.ori_reproduce[:, 2], label="orientation z")
    plt.legend()
    plt.savefig(os.path.join('./simulation_result/' + filename + '/' + filename + 'orientation.svg'))
    plt.savefig(os.path.join('./simulation_result/' + filename + '/' + filename + 'orientation.jpg'))

    plt.figure(2)
    plt.plot(record.dori_reproduce[:, 0], label="diff orientation x")
    plt.plot(record.dori_reproduce[:, 1], label="diff orientation y")
    plt.plot(record.dori_reproduce[:, 2], label="diff orientation z")
    plt.legend()

    # plt.figure(3)
    # plt.plot(np.array(record.robot_envelopes[0].orientations1)[:, 0], label="bx")
    # plt.plot(np.array(record.robot_envelopes[0].orientations1)[:, 1], label="by")
    # plt.plot(np.array(record.robot_envelopes[0].orientations1)[:, 2], label="bz")
    # plt.legend()
    # plt.savefig(os.path.join('./simulation_result/' + filename + '/' + filename + 'bx1.svg'))
    # plt.savefig(os.path.join('./simulation_result/' + filename + '/' + filename + 'bx1.jpg'))

    plt.figure(4)
    # orientations2 is recorded by the "Cylinder" robot envelope (see utils/SDF.py).
    # Guard against empty logs to avoid IndexError when converting to numpy.
    if len(record.robot_envelopes) > 1 and len(record.robot_envelopes[1].orientations2) > 0:
        bx2 = np.asarray(record.robot_envelopes[1].orientations2)
        plt.plot(bx2[:, 0], label="bx")
        plt.plot(bx2[:, 1], label="by")
        plt.plot(bx2[:, 2], label="bz")
    else:
        print("[warn] orientations2 is empty; skip bx2 plot")
    plt.legend()
    plt.savefig(os.path.join('./simulation_result/' + filename + '/' + filename + 'bx2.svg'))
    plt.savefig(os.path.join('./simulation_result/' + filename + '/' + filename + 'bx2.jpg'))

    # plt.figure(5)
    # plt.plot(np.array(record.robot_envelopes[0].orientations3)[:, 0], label="bx")
    # plt.plot(np.array(record.robot_envelopes[0].orientations3)[:, 1], label="by")
    # plt.plot(np.array(record.robot_envelopes[0].orientations3)[:, 2], label="bz")
    # plt.legend()
    # plt.savefig(os.path.join('./simulation_result/' + filename + '/' + filename + 'bx3.svg'))
    # plt.savefig(os.path.join('./simulation_result/' + filename + '/' + filename + 'bx3.jpg'))

    plt.figure(6)
    plt.plot(np.array(record.Bs)[:,0,0], label="CBF")
    plt.plot(np.zeros_like(np.array(record.Bs)[:,0,0]), label="zero")
    plt.legend()
    plt.show()

    # plt.figure(6)
    # plt.plot(np.linalg.norm(np.array(record.robot_envelopes[0].centers1)-np.array(record.robot_envelopes[0].centers2), axis=1), label="center_bias")
    # plt.legend()
    # plt.show()
    # plt.savefig(os.path.join('./simulation_result/' + filename + '/' + filename + 'center_bias.svg'))
    # plt.savefig(os.path.join('./simulation_result/' + filename + '/' + filename + 'bx2.jpg'))

    write_and_print('######################################### CBF #########################################', filename=filename)
    # write_and_print(f'The whole trajectory takes {record.y_reproduce.shape[0]*0.008} s', filename=filename)
    # write_and_print(f'Collision with obstacle : {check_in_obstacle(record)}', filename=filename)
    # min_dis_obstacle = min_distance_to_point(record.y_reproduce, dmp.ob.center)
    # write_and_print(f'Minimum distance to obstacle is {1000*min_dis_obstacle:5f} mm', filename=filename)

    # avg_dis_track = avg_min_distance_to_line(record.y_reproduce, track_setting['Pini'], track_setting['Pend'])
    # write_and_print(f'Average distance to original command is {1000*avg_dis_track:5f} mm', filename=filename)

    # min_dis_obstacle_dyn = min_distance_to_obstacle(record.y_reproduce, dmp.ob_centers)
    # write_and_print(f'Minimum distance to dynamic obstacle is {1000*min_dis_obstacle_dyn:5f} mm', filename=filename)

    write_and_print(f'Distance to goal on each axis ({1000*(record.y_reproduce[-1, 0]-record.y_demo[-1, 0]):5f}, {1000*(record.y_reproduce[-1, 1]-record.y_demo[-1, 1]):5f}, {1000*(record.y_reproduce[-1, 2]-record.y_demo[-1, 2]):5f}) mm', filename=filename)
    write_and_print(f'Distance to goal is {1000*np.linalg.norm(record.y_reproduce[-1]-record.y_demo[-1]):5f} mm', filename=filename)
    return record

def sim(filename):
    records = []
    record = dmp_cbf()

    directory = './simulation_result/' + filename + '/'
    os.makedirs(directory, exist_ok=True)
    record.save_to_file(directory + "state_record.pkl")

    records.append(record)
    # save_record_to_txt(record, save_dir=f"./simulation_result/{filename}/")
    # draw_demo(record)

    # draw_all_path_modified(records, fig_idx=0, proportion=25, filename=filename)
    # draw_all_path_modified(records, fig_idx=1, proportion=50, filename=filename)
    # draw_all_path_modified(records, fig_idx=2, proportion=75, filename=filename)
    # draw_all_path_modified(records, fig_idx=3, proportion=100, filename=filename)
    # draw_all_error_modified(records, [0.400,  0.280, 0.150], [0.600, -0.250, 0.200], filename=filename)
    draw_all_state_modified(records, filename=filename)
    draw_cbf_modified(records, filename=filename)
    draw_all_path_anime_modified(records, filename=filename) 
    

if __name__ == "__main__":
    track_setting = {
        'Pini'      : np.array([0.40,  0.20, 0.20]),#[0.40,  0.20, 0.20] [0.599448, -0.298619, 0.269807] [0.60, -0.30, 0.23] [0.60, -0.30, 0.35]
        'Pend'      : np.array([0.60, -0.30, 0.27]),#[0.60, -0.30, 0.27] [0.60, -0.30, 0.23] [0.60, -0.30, 0.35] [0.40,  0.20, 0.32]
        'Amax'      : np.array([  0.2,    0.2,   0.2]),
        'aavg'      : np.array([  0.7,    0.7,   0.7]),
        'Vmax'      : np.array([ 0.05,   0.05,  0.05]),
        'sampT'     : 0.008,
        'eff'       : np.array([0, math.pi, 0])
    }

    Cmds = gen_Scurve(sCurve_Params(track_setting))
    command = Cmds[0]
    y_demo = command.P.T
    dy_demo = command.V.T
    ddy_demo = command.A.T

    # save_dir="./simulation_result/"
    # os.makedirs(save_dir, exist_ok=True)
    # np.savetxt(os.path.join(save_dir, "y_demo.txt"), y_demo.T,
    #            fmt="%.6f", delimiter="\t")

    filename = 'SDF_CBF_'
    sim(filename)

    plt.show()