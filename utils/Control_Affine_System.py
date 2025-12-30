import numpy as np
from numpy import sin, cos
import sympy as sp
import cvxopt as cvx
import math

import time
import os

class QP_PARAMS():
    A = None
    b = None
    H = None
    q = None

class CBF_CLF_PARAMS():
    B  = None  #  CBF
    dB = None  # dCBF
    V  = None  #  CLF
    dV = None  # dCLF

    clf_rate = None  # lambda
    cbf_rate = None  # gamma

    weight_input = None  # H
    weight_slack = None  # p
    u_bound      = None  # control input bound

class Obstacle:
    """Geometric envelope for robot links / obstacles.

    Refactor: the original project defined most fields as *class attributes*,
    which makes them shared across all instances. This __init__ makes them
    instance attributes, so each Obstacle keeps its own state.
    """
    def __init__(self, type: str | None = None):
        # basic identity
        self.type = type

        # ---- pose / kinematics ----
        self.center_x = None
        self.center_y = None
        self.center_z = None
        self.center = None  # np.ndarray(3,)

        self.velocity_x = 0.0
        self.velocity_y = 0.0
        self.velocity_z = 0.0
        self.velocity = np.array([self.velocity_x, self.velocity_y, self.velocity_z], dtype=float)
        self.v = float(np.linalg.norm(self.velocity))

        # orientation (Euler) and direction axis (bx)
        self.ori = np.zeros(3)
        self.bx = np.array([1.0, 0.0, 0.0], dtype=float)
        self.ori_type = False  # project-specific flag

        # initialization rotation and bias (used by SDF_CBF)
        self.ini_Rot = np.eye(3)
        self.center_bias = np.zeros(3)

        # ---- geometry ----
        self.radius = None
        self.length = None
        self.radius_min = None
        self.radius_max = None
        self.U = None
        self.Q = None

        # safety scaling
        self.safe_dis = 1.0

        # sampling / recording controls
        self.obs = 1
        self.save = False

        # ---- recorded trajectories / shapes (used by visualization & SDF logging) ----
        self.centers = []
        self.orientations = []

        self.centers1 = []
        self.orientations1 = []
        self.centers2 = []
        self.orientations2 = []
        self.centers3 = []
        self.orientations3 = []

        self.rots = []
        self.rots1 = []
        self.rots2 = []
class Control_Input():
    def __init__(self, ctrl_type):
        self.ctrl_type = ctrl_type
        self.q = None
        self.dq = None
        self.ddq = None
        self.q_cmd = None
        self.dq_cmd = None
        self.ddq_cmd = None

        self.q_goal    = None
        self.P_goal    = None
        self.goal_error = None

        self.jacobian = None
        self.V_max = None
        self.A_max = None
        self.W_max = None

        self.dim = None

class Control_System():
    def __init__(self, system_name, use_create_func):
        self.system_name = system_name
        if use_create_func:
            self.create_func()
    
    def create_func(self):
        x, f, g = self.define_System()
        cbf, dcbf = self.define_CBF(x)
        clf, dclf = self.define_CLF(x)

        if f is not None and g is not None:
            self.write_func_to_txt('f',  f, '(self, x)', isArray=True)
            self.write_func_to_txt('g',  g, '(self, x)', isArray=True)
        self.load_function_from_txt('f')
        self.load_function_from_txt('g')

        # if cbf is not None:
        #     self.write_func_to_txt('cbf',  cbf, '(self, x)')
        #     self.write_func_to_txt('dcbf', dcbf, '(self, x)', isArray=True)
        # self.load_function_from_txt('cbf')
        # self.load_function_from_txt('dcbf')

        if clf is not None:
            self.write_func_to_txt('clf',  clf, '(self, x)')
            self.write_func_to_txt('dclf', dclf, '(self, x)', isArray=True)
        self.load_function_from_txt('clf')
        self.load_function_from_txt('dclf')

    def load_function_from_txt(self, func_name):
        path = './utils/' + self.system_name + '/func_txt_file/'
        file_path = path + func_name + '.txt'
        with open(file_path, 'r') as file:
            function_code = file.read()
            try:
                exec(function_code, globals(), locals())
                setattr(self, func_name, locals()[func_name])
            except SyntaxError:
                print('Invalid function definition in the ' + func_name + '.txt file.')

    def write_func_to_txt(self, func_name, content, input_str, isArray = False):
        path = './utils/' + self.system_name + '/func_txt_file/'
        file_path = path + func_name + '.txt'

        return_value = str(content)
        start_index = return_value.find("[[")
        end_index   = return_value.rfind("]]")
        return_value = return_value[start_index+1 : end_index+1]
        
        with open(file_path, 'w') as file:
            file.write('def ' + func_name + input_str + ':\n')
            if isArray:
                file.write('\treturn np.array([' + return_value + '])')
            else:
                file.write('\treturn ' + return_value)

    def create_constraints(self, u_ref, cbf=None, dcbf=None):
        qp_params = QP_PARAMS()
        x = self.state.squeeze()
        f = self.f(self, x)
        g = self.g(self, x)

        qp_params.A = np.empty((0, self.u_dim))
        qp_params.b = np.empty((0, 1))

        constraint_num = 0

        if self.use_CLF:
            V    = np.array(self.clf(self, x)).reshape(-1, 1)
            dclf = self.dclf(self, x).reshape(V.shape[0], self.state_dim)
            LfV  = np.dot(dclf, f)
            LgV  = np.dot(dclf, g)
            qp_params.A = np.concatenate((qp_params.A, LgV), axis=0)
            qp_params.b = np.concatenate((qp_params.b, -LfV - self.cbf_clf_params.clf_rate * V), axis=0)
            constraint_num += V.shape[0]
            self.Vs = np.append(self.Vs, V)

        if self.use_CBF:
            B    = np.array(cbf).reshape(-1, 1)
            dcbf = np.array(dcbf).reshape(B.shape[0], 9)

            LfB  = np.dot(dcbf, f).reshape(-1, 1)
            LgB  = np.dot(dcbf, g)
            # print("qp_params.A :" , qp_params.A.shape)
            # print("LgB :" , LgB.shape)
            qp_params.A = np.concatenate((qp_params.A, -LgB), axis=0)
            # print("qp_params.b :" , qp_params.b.shape)
            # print("LfB :" , LfB.shape)
            # print("B :" , B.shape)
            # print("LfB + ...:" , (LfB + self.cbf_clf_params.cbf_rate * B).shape)
            qp_params.b = np.concatenate((qp_params.b, LfB + self.cbf_clf_params.cbf_rate * B), axis=0)
            constraint_num += B.shape[0]
            self.Bs.append(B)
            self.dBs.append(dcbf.tolist()[0])

        if self.use_input_bound:
            qp_params.A = np.concatenate((qp_params.A, np.eye(self.u_dim), -np.eye(self.u_dim)), axis=0)
            qp_params.b = np.concatenate((qp_params.b, self.cbf_clf_params.u_bound*np.ones((2*self.u_dim, 1))), axis=0)
            constraint_num += 2

        # print("A_cvx : ", qp_params.A)
        # print("b_cvx : ", qp_params.b)
        # print("===================================================")

        if self.use_slack:
            temp_slack_constrint = np.concatenate(([[-1]], np.zeros((constraint_num-1, 1))), axis=0)
            qp_params.A = np.concatenate((qp_params.A, temp_slack_constrint), axis=1)
            qp_params.H =  2.0 * np.eye(self.u_dim+1)
            qp_params.H[-1, -1] = self.cbf_clf_params.weight_slack
            qp_params.q = -0.0 * np.dot(np.eye(self.u_dim+1), np.concatenate((u_ref, [[0]]), axis=0))
        else:
            # qp_params.H =  2.0 * np.eye(self.u_dim)
            weights = [1e3, 1e3, 1e3, 0.05, 0.05, 0.05]#1e10, 1e10, 1e10, 0.05, 0.05, 0.05
            qp_params.H = np.diag(weights)
            qp_params.q = -0.0 * np.dot(np.eye(self.u_dim), u_ref)
        
        # print("H_cvx : ", qp_params.H)
        # print("q_cvx : ", qp_params.q)        

        return qp_params

    def ctrl_qp(self, qp_params):
        A_cvx = cvx.matrix(qp_params.A)
        b_cvx = cvx.matrix(qp_params.b)
        H_cvx = cvx.matrix(qp_params.H)
        q_cvx = cvx.matrix(qp_params.q)

        cvx.solvers.options['show_progress'] = False
        solution = cvx.solvers.qp(P=H_cvx, q=q_cvx, G=A_cvx, h=b_cvx)
        u_optimal = np.array(solution['x'])
        return u_optimal
    
    def define_System(self):
        x = None
        f = None
        g = None
        return x, f, g
    
    def define_CBF(self, x):
        cbf = None
        dcbf = None
        return cbf, dcbf 
        
    def define_CLF(self, x):
        clf = None
        dclf = None
        return clf, dclf 

