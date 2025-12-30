import numpy as np
import matplotlib.pyplot as plt
import math

from utils.Control_Affine_System import *
from utils.DMP.Canonical_System import CanonicalSystem
import os
from utils.SDF import SDF_CBF

class DMP_Params():
    sampT = 0.008
    # sampT = 0.001

    P_ini = None
    q_ini = None

    P_max = None
    V_max = 0.1
    A_max = 0.5

    PCmd = None
    VCmd = None
    ACmd = None


class _FuncTxtLoader:
    """Load pre-generated functions from txt files.

    This extracts the file-I/O responsibility from Control_System.
    In the midterm report, DMP inheriting Control_System was flagged as
    'Refused Bequest' (it only needed a small subset of the base class).
    """

    system_name: str = "DMP"

    def load_function_from_txt(self, func_name: str):
        path = './utils/' + self.system_name + '/func_txt_file/'
        file_path = path + func_name + '.txt'
        with open(file_path, 'r') as file:
            function_code = file.read()
            exec(function_code, globals(), locals())
            setattr(self, func_name, locals()[func_name])

    def load_default_functions(self):
        # f/g are required by create_constraints()
        self.load_function_from_txt('f')
        self.load_function_from_txt('g')
        # CLF funcs are optional depending on self.use_CLF
        self.load_function_from_txt('clf')
        self.load_function_from_txt('dclf')


class _QPController:
    """QP builder/solver extracted from Control_System."""

    def create_constraints(self, u_ref, cbf=None, dcbf=None):
        qp_params = QP_PARAMS()
        x = self.state.squeeze()
        f = self.f(self, x)
        g = self.g(self, x)

        qp_params.A = np.empty((0, self.u_dim))
        qp_params.b = np.empty((0, 1))

        constraint_num = 0

        if getattr(self, 'use_CLF', False):
            V = np.array(self.clf(self, x)).reshape(-1, 1)
            dclf = self.dclf(self, x).reshape(V.shape[0], self.state_dim)
            LfV = np.dot(dclf, f)
            LgV = np.dot(dclf, g)
            qp_params.A = np.concatenate((qp_params.A, LgV), axis=0)
            qp_params.b = np.concatenate((qp_params.b, -LfV - self.cbf_clf_params.clf_rate * V), axis=0)
            constraint_num += V.shape[0]
            self.Vs = np.append(self.Vs, V)

        if getattr(self, 'use_CBF', False):
            B = np.array(cbf).reshape(-1, 1)
            dcbf = np.array(dcbf).reshape(B.shape[0], 9)
            LfB = np.dot(dcbf, f).reshape(-1, 1)
            LgB = np.dot(dcbf, g)
            qp_params.A = np.concatenate((qp_params.A, -LgB), axis=0)
            qp_params.b = np.concatenate((qp_params.b, LfB + self.cbf_clf_params.cbf_rate * B), axis=0)
            constraint_num += B.shape[0]
            self.Bs.append(B)
            self.dBs.append(dcbf.tolist()[0])

        if getattr(self, 'use_input_bound', False):
            qp_params.A = np.concatenate((qp_params.A, np.eye(self.u_dim), -np.eye(self.u_dim)), axis=0)
            qp_params.b = np.concatenate((qp_params.b, self.cbf_clf_params.u_bound * np.ones((2 * self.u_dim, 1))), axis=0)
            constraint_num += 2

        if getattr(self, 'use_slack', False):
            temp_slack_constrint = np.concatenate(([[-1]], np.zeros((constraint_num - 1, 1))), axis=0)
            qp_params.A = np.concatenate((qp_params.A, temp_slack_constrint), axis=1)
            qp_params.H = 2.0 * np.eye(self.u_dim + 1)
            qp_params.H[-1, -1] = self.cbf_clf_params.weight_slack
            qp_params.q = -0.0 * np.dot(np.eye(self.u_dim + 1), np.concatenate((u_ref, [[0]]), axis=0))
        else:
            weights = [1e3, 1e3, 1e3, 0.05, 0.05, 0.05]
            qp_params.H = np.diag(weights)
            qp_params.q = -0.0 * np.dot(np.eye(self.u_dim), u_ref)

        return qp_params

    def ctrl_qp(self, qp_params):
        A_cvx = cvx.matrix(qp_params.A)
        b_cvx = cvx.matrix(qp_params.b)
        H_cvx = cvx.matrix(qp_params.H)
        q_cvx = cvx.matrix(qp_params.q)

        cvx.solvers.options['show_progress'] = False
        solution = cvx.solvers.qp(P=H_cvx, q=q_cvx, G=A_cvx, h=b_cvx)
        return np.array(solution['x'])

class DMP(_QPController, _FuncTxtLoader):
    def __init__(self, ctrl_type = 'None', state_dim=9, u_dim=3, n_bfs=10, \
                 dt_dmp=0, alpha_y=None, beta_y=None, alpha_x=None,  **kwargs):
        # Refused Bequest fix: DMP no longer subclasses Control_System.
        # It only mixes-in the QP and function-loading parts it actually uses.
        self.system_name = 'DMP'
        self.load_default_functions()

        self.params = DMP_Params()
        self.state_dim = state_dim
        self.u_dim = 6

        self.steering_angle = []
        self.d_steering_angle = []
        
        self.cbf_clf_params = CBF_CLF_PARAMS()
        self.cbf_clf_params.clf_rate = 0.01
        self.cbf_clf_params.cbf_rate = 100.0 # 100.0
        self.cbf_clf_params.weight_input = 1
        self.cbf_clf_params.weight_slack = 2e-3
        self.cbf_clf_params.u_bound = 5

        # Modified Steering Angle
        self.gamma_steer_1 = 1000
        self.eta_steer = 20/math.pi # 10/math.pi ~ 30/math.pi
        self.mu_steer  = 30        # 0 ~ 1
        self.gamma_steer_2 = 0.02
        self.mu_steer_2 = 0.4       # 0 ~ 1
        self.rho_steer  = 0.1

        self.ctrl_input = Control_Input(ctrl_type)
        self.ctrl_input.dim = u_dim
        self.ctrl_input.V_max = self.params.V_max
        self.ctrl_input.A_max = self.params.A_max
        self.ctrl_input.P_goal = np.array([-0.534,  -0.138, 0.200]).reshape(-1, 1)

        self.signed_distance_func = SDF_CBF()
        self.cbf = self.signed_distance_func.SDF
        self.dcbf = self.signed_distance_func.dSDF
        
        self.safe_steering_dis = 0.1

        self.tau_max = 10.0
        self.r_min = 0.20
        self.r0 = self.r_min * (1 - 1 / self.tau_max**2)
        self.tua_max_counter = 0
        self.last_tau = 1.0

        ## DMP params
        self.n_dmps = 3
        self.n_bfs  = n_bfs
        self.dt_dmp = dt_dmp

        self.y0 = np.zeros(self.n_dmps)
        self.goal = np.ones(self.n_dmps)
        self.forcing_term = np.zeros(self.n_dmps)

        alpha_y_tmp = 60 if alpha_y is None else alpha_y
        beta_y_tmp = alpha_y_tmp / 4.0  if beta_y is None else beta_y
        self.alpha_y = np.ones(self.n_dmps) * alpha_y_tmp
        self.beta_y = np.ones(self.n_dmps) * beta_y_tmp
        self.tau = 1.0
        self.delta = np.ones((self.n_dmps, 1))

        self.w = np.zeros((self.n_dmps, n_bfs))
        self.psi_centers = np.zeros(self.n_bfs)
        self.psi_h = np.zeros(self.n_bfs)

        # canonical system
        self.alpha_x = alpha_x
        self.cs = CanonicalSystem(alpha_x=self.alpha_x, dt=self.dt_dmp, **kwargs)
        self.timesteps = round(self.cs.run_time / self.dt_dmp)

        self.Vs = np.empty((0, 1))
        self.Bs = []
        self.taus = np.array([1.0])
        self.dBs = [] 

        self.couplings_1 = []
        self.couplings_2 = []

        self.obstacle_envelopes = None
        self.robot_envelopes = None
        
        # reset state
        self.reset_state()

        # Orientation params
        m_d = 400.0 #150 400
        self.M_d = m_d * np.eye(3)
        self.M_d_inv = np.linalg.inv(self.M_d)

        k_d = 50.0 #300.0
        self.K_d = k_d * np.eye(3)

        # b_d = 2 * np.sqrt(k_d * m_d)
        b_d = 2 * 0.7*np.sqrt(k_d * m_d)
        self.B_d = b_d * np.eye(3)
        self.B_d_inv = np.linalg.inv(self.B_d)
    
    def mode(self):
        mode = ''
        if self.use_CLF:
            mode += 'CLF_'
        if self.use_CBF:
            mode += 'CBF_'
        if self.use_input_bound:
            mode += 'Bound_'
        if self.use_slack:
            mode += 'slack_'
        if self.use_tau_tuning:
            mode += 'tau_'
        return mode

    def check_flag(self):
        flag = False
        # print(f"Current position ({self.y[0]:.4f}, {self.y[1]:.4f}, {self.y[2]:.4f})")
        goal_error = self.goal - self.y
        goal_ori_error = self.ori_original - self.ori
        # print(f"Currnet distance to Goal {np.linalg.norm(goal_error):.4f} (m)")
        # flag = True if (np.linalg.norm(goal_error) > 0.0015) else False
        flag = True if (np.linalg.norm(goal_error) > 0.0015) or (np.linalg.norm(goal_ori_error) > 0.1) else False
        return flag

    def define_System(self):
        y1, y2, y3, dy1, dy2 , dy3 = sp.symbols('x[0] x[1] x[2] x[3] x[4] x[5]')
        x = sp.Matrix([y1, y2, y3, dy1, dy2 , dy3])
        return x, None, None
    
    def define_CBF(self, state):
        sampT, ob_a, ob_b, ob_c, ob_x, ob_y, ob_z = \
            sp.symbols('self.params.sampT \
                        self.ob.radius_x self.ob.radius_y self.ob.radius_z\
                        self.ob.center_x self.ob.center_y self.ob.center_z')
        X = state[0] + state[3] * sampT
        Y = state[1] + state[4] * sampT
        Z = state[2] + state[5] * sampT

        cbf  = sp.Matrix([((X - ob_x)**2 / ob_a**2 + (Y - ob_y)**2 / ob_b**2 + (Z - ob_z)**2 / ob_c**2 - 1)])
        dcbf = cbf.jacobian(state)
        return cbf, dcbf 
        
    def define_CLF(self, state):
        sampT, goal_x, goal_y, goal_z, alpha_y1, beta_y1, alpha_y2, beta_y2, alpha_y3,  beta_y3= \
            sp.symbols('self.params.sampT \
                        self.y_goal[0] self.y_goal[1] self.y_goal[2]\
                        self.alpha_y[0] self.beta_y[0]\
                        self.alpha_y[1] self.beta_y[1]\
                        self.alpha_y[2] self.beta_y[2]')
        X = state[0] + state[3] * sampT
        Y = state[1] + state[4] * sampT
        Z = state[2] + state[5] * sampT
        
        clf = sp.Matrix([0.5*alpha_y1*beta_y1*(X - goal_x)**2 + 0.5*alpha_y2*beta_y2*(Y - goal_y)**2 + 0.5*alpha_y3*beta_y3*(Z - goal_z)**2 \
                         + 0.5*(state[3]**2 + state[4]**2 +state[5]**2)])
        dclf = clf.jacobian(state)
        return clf, dclf

    def reset_state(self):
        self.y = self.y0.copy()
        self.dy = np.zeros(self.n_dmps)
        self.ddy = np.zeros(self.n_dmps)  

        self.ori = np.zeros(self.n_dmps)
        self.ori[0] = 0.0
        self.ori[1] = 0.0
        self.ori[2] = 0.0
        self.ori_original = self.ori.copy()
        self.dori = np.zeros(self.n_dmps)
        self.bx = np.zeros(self.n_dmps)

        self.y_no_coupling = self.y0.copy()
        self.dy_no_coupling = np.zeros(self.n_dmps)
        self.ddy_no_coupling = np.zeros(self.n_dmps)

        self.state = np.concatenate((self.y, self.dy))
        self.cs.reset_state()
        self.coupling_term = np.zeros((self.u_dim, 1))
        self.coupling_terms = np.zeros((self.u_dim, 1))

    def generate_psi_centers(self):
        i = np.linspace(0, self.n_bfs-1, self.n_bfs)
        self.psi_centers = np.exp(-self.cs.alpha_x * i * self.cs.run_time / self.n_bfs)
    
    def generate_psi_hs(self):
        self.psi_hs = 1 / np.diff(self.psi_centers)**2
        self.psi_hs = np.append(self.psi_hs, self.psi_hs[-1])

    def generate_psi(self, x):
        if isinstance(x, np.ndarray):
            x = x[:, None]
        self.psi = np.exp(-self.psi_hs * (x - self.psi_centers)**2) 
    
    def generate_weights(self, f_target):
        for d in range(self.n_dmps):
            for b in range(self.n_bfs):
                numer = np.sum(self.cs.x_track * self.psi[:,b] * f_target[:,d])
                denom = np.sum(self.cs.x_track**2 * self.psi[:,b])

                self.w[d, b] = numer / denom
                
        self.w = np.nan_to_num(self.w)

    def learning(self, y_demo, dy_demo, ddy_demo, plot=False):
        self.cs = CanonicalSystem(alpha_x=self.alpha_x, dt=self.dt_dmp)
        self.y0   = y_demo[:,0].copy()
        self.goal = y_demo[:,-1].copy()
        self.y_demo = y_demo.copy()

        self.generate_psi_centers()
        self.generate_psi_hs()
        self.cs.run()
        self.generate_psi(self.cs.x_track)

        f_target = np.zeros((y_demo.shape[1], self.n_dmps))
        for d in range(self.n_dmps):
            f_target[:,d] = ddy_demo[d]/self.alpha_y[d]/self.beta_y[d] \
                            - (self.goal[d] - self.y_demo[d]) + dy_demo[d]/self.beta_y[d] \
                            + (self.goal[d] - self.y0[d]) * self.cs.x_track
        
        self.generate_weights(f_target)

        if plot is True:
            plt.figure(4)
            plt.subplot(211)
            plt.plot(self.psi)
            plt.title('basis functions')

            plt.subplot(212)
            plt.plot(f_target[:,1])
            plt.plot(np.sum(self.psi * self.w[1], axis=1) * self.cs.x_track / np.sum(self.psi, axis=1))
            plt.legend(['f_target', 'w*psi'])
            plt.title('DMP forcing function')
            plt.tight_layout()
            plt.show()

        # reset state
        self.reset_state()

    def reproduce(self, tau=None, initial=None, goal=None, pso=False):
        """Generate a reproduced trajectory.

        Refactor: the original implementation was flagged as a *Long Method* and
        contained large commented debug blocks (*Dead Code*). This version keeps
        behavior but delegates to small helpers.
        """

        self.y_goal = self.y_demo[:, -1].copy()
        if initial is not None:
            self.y0 = initial
        if goal is not None:
            self.goal = goal

        self.reset_state()
        self._init_reproduction_buffers()

        if pso:
            # PSO mode: fixed-length rollout
            for _ in range(self.y_demo.shape[1] - 1):
                y, dy, ddy = self.step(tau=tau)
                self._append_reproduction_step(y, dy, ddy)
            return self.y_reproduce, self.dy_reproduce, self.ddy_reproduce

        # Normal mode: run until the canonical system stops
        while self.check_flag():
            try:
                (y, dy, ddy,
                 y_nc, dy_nc, ddy_nc,
                 ori, dori, bx) = self.step(tau=tau)
            except Exception:
                # Keep the original fallback behavior, but avoid swallowing errors silently.
                print("Failed to generate y_reproduce !!!")
                self._append_reproduction_step(np.zeros(3), np.zeros(3), np.zeros(3))
                return self.y_reproduce, self.dy_reproduce, self.ddy_reproduce

            self._append_reproduction_step(y, dy, ddy)
            self._append_reproduction_no_coupling_step(y_nc, dy_nc, ddy_nc)
            self._append_orientation_step(ori, dori, bx)

        return self.y_reproduce, self.dy_reproduce, self.ddy_reproduce

    def _init_reproduction_buffers(self):
        self.y_reproduce = self.y0.reshape(-1, 1).T
        self.dy_reproduce = np.zeros((1, 3))
        self.ddy_reproduce = np.zeros((1, 3))

        self.ori_reproduce = self.ori.reshape(-1, 1).T
        self.dori_reproduce = self.dori.reshape(-1, 1).T
        self.bx_reproduce = self.bx.reshape(-1, 1).T

        self.y_reproduce_no_coupling = self.y0.reshape(-1, 1).T
        self.dy_reproduce_no_coupling = np.zeros((1, 3))
        self.ddy_reproduce_no_coupling = np.zeros((1, 3))

    def _append_reproduction_step(self, y, dy, ddy):
        self.y_reproduce = np.concatenate((self.y_reproduce, np.asarray(y).reshape(-1, 1).T), axis=0)
        self.dy_reproduce = np.concatenate((self.dy_reproduce, np.asarray(dy).reshape(-1, 1).T), axis=0)
        self.ddy_reproduce = np.concatenate((self.ddy_reproduce, np.asarray(ddy).reshape(-1, 1).T), axis=0)

    def _append_reproduction_no_coupling_step(self, y, dy, ddy):
        self.y_reproduce_no_coupling = np.concatenate((self.y_reproduce_no_coupling, np.asarray(y).reshape(-1, 1).T), axis=0)
        self.dy_reproduce_no_coupling = np.concatenate((self.dy_reproduce_no_coupling, np.asarray(dy).reshape(-1, 1).T), axis=0)
        self.ddy_reproduce_no_coupling = np.concatenate((self.ddy_reproduce_no_coupling, np.asarray(ddy).reshape(-1, 1).T), axis=0)

    def _append_orientation_step(self, ori, dori, bx):
        self.ori = np.asarray(ori).reshape(-1)
        self.dori = np.asarray(dori).reshape(-1)
        self.bx = np.asarray(bx).reshape(-1)
        self.ori_reproduce = np.concatenate((self.ori_reproduce, self.ori.reshape(-1, 1).T), axis=0)
        self.dori_reproduce = np.concatenate((self.dori_reproduce, self.dori.reshape(-1, 1).T), axis=0)
        self.bx_reproduce = np.concatenate((self.bx_reproduce, self.bx.reshape(-1, 1).T), axis=0)

    def step(self, tau=None):
        tau = self._resolve_tau(tau)
        self.taus = np.append(self.taus, tau)

        x, psi = self._canonical_and_basis(tau)
        sampT = getattr(self.params, 'sampT', 0.008)

        # 1) Base DMP dynamics (with optional prediction state for CBF)
        y_temp, dy_temp, ori_temp = self._integrate_base_dmp(tau=tau, x=x, psi=psi, sampT=sampT)

        # 2) Compute + apply coupling (QP/CBF)
        self._apply_coupling_if_enabled(tau=tau, x=x, sampT=sampT, y_temp=y_temp, dy_temp=dy_temp, ori_temp=ori_temp)

        # 3) Maintain the "no coupling" rollout for comparison/plots
        self._update_no_coupling_rollout(tau=tau, x=x, psi=psi, sampT=sampT)

        return (self.y, self.dy, self.ddy,
                self.y_no_coupling, self.dy_no_coupling, self.ddy_no_coupling,
                self.ori, self.dori, self.bx)

    def _resolve_tau(self, tau):
        if tau is None:
            tau = self.tau
        if getattr(self, 'use_tau_tuning', False):
            has_c = any(abs(term) > 0.0 for term in getattr(self, 'coupling_term', np.zeros(6)))
            if has_c and getattr(self, 'use_CBF', False):
                tau = self.tau_tuning()
            elif not getattr(self, 'use_CBF', False):
                tau = self.tau_tuning()
        return tau

    def _canonical_and_basis(self, tau):
        x = self.cs.step_discrete(tau)
        psi = np.exp(-self.psi_hs * (x - self.psi_centers) ** 2)
        return x, psi

    def _integrate_base_dmp(self, tau, x, psi, sampT):
        """Integrate the base DMP dynamics for one step.

        If use_coupling=True, this computes the predicted (y_temp, dy_temp, ori_temp)
        used for CBF evaluation *without* applying the coupling term yet (matching the
        original implementation).
        """
        y_temp = np.zeros_like(self.y)
        dy_temp = np.zeros_like(self.dy)
        ori_temp = self.ori.copy()

        for d in range(self.n_dmps):
            self.forcing_term[d] = np.dot(psi, self.w[d]) * x / np.sum(psi)
            self.ddy[d] = (
                self.alpha_y[d] * (self.beta_y[d] * (self.goal[d] - self.y[d])) / (tau ** 2)
                - self.alpha_y[d] * (self.dy[d]) / tau
                - self.alpha_y[d] * self.beta_y[d] * (self.goal[d] - self.y0[d]) * x / (tau ** 2)
                + self.alpha_y[d] * self.beta_y[d] * self.forcing_term[d] / (tau ** 2)
            )

            if getattr(self, 'use_coupling', False):
                # Predict next state without C-term (for computing C-term)
                dy_temp[d] = self.dy[d] + self.ddy[d] * sampT
                y_temp[d] = self.y[d] + dy_temp[d] * sampT

                if d == 0:
                    # Orientation prediction without C-term (kept to match original behavior)
                    dori_temp = self.B_d_inv @ self.K_d @ (
                        self.ori_original.reshape(-1, 1) - self.ori.reshape(-1, 1)
                    ).reshape(-1)
                    ori_temp += dori_temp * sampT

                    self.ddori = (
                        self.M_d_inv @ self.B_d @ (-self.dori.reshape(-1, 1)).reshape(-1)
                        + self.M_d_inv @ self.K_d @ (
                            self.ori_original.reshape(-1, 1) - self.ori.reshape(-1, 1)
                        ).reshape(-1)
                    )
                    self.dori += self.ddori * sampT
                    ori_temp += self.dori * sampT
            else:
                # No coupling: update translation directly
                self.dy[d] += self.ddy[d] * sampT
                self.y[d] += self.dy[d] * sampT

        return y_temp, dy_temp, ori_temp

    def _apply_coupling_if_enabled(self, tau, x, sampT, y_temp, dy_temp, ori_temp):
        if not getattr(self, 'use_coupling', False):
            self.state = np.concatenate((self.y, self.dy, self.ori))
            return

        # State used for CBF/QP evaluation
        self.state = np.concatenate((y_temp, dy_temp, ori_temp))
        self.coupling_term = self.gen_coupling_term()
        self.coupling_terms = np.append(self.coupling_terms, self.coupling_term, axis=1)

        # Apply coupling term to translation
        for d in range(self.n_dmps):
            self.ddy[d] = (
                self.alpha_y[d] * (self.beta_y[d] * (self.goal[d] - self.y[d])) / (tau ** 2)
                - self.alpha_y[d] * (self.dy[d]) / tau
                - self.alpha_y[d] * self.beta_y[d] * (self.goal[d] - self.y0[d]) * x / (tau ** 2)
                + self.alpha_y[d] * self.beta_y[d] * self.forcing_term[d] / (tau ** 2)
                + self.coupling_term[d] / (tau ** 2)
            )
            self.dy[d] += self.ddy[d] * sampT
            self.y[d] += self.dy[d] * sampT

        # Apply coupling term to orientation
        self.ddori = (
            self.M_d_inv @ self.B_d @ (-self.dori.reshape(-1, 1)).reshape(-1)
            + self.M_d_inv @ self.K_d @ (self.ori_original.reshape(-1, 1) - self.ori.reshape(-1, 1)).reshape(-1)
            + self.M_d_inv @ self.coupling_term[3:].reshape(-1)
        )
        self.dori += self.ddori * sampT
        self.ori += self.dori * sampT
        self.bx = np.array([
            np.cos(self.ori[0]) * np.cos(self.ori[1]),
            np.sin(self.ori[0]) * np.cos(self.ori[1]),
            -np.sin(self.ori[1]),
        ])

        self.state = np.concatenate((self.y, self.dy, self.ori))

    def _update_no_coupling_rollout(self, tau, x, psi, sampT):
        for d in range(self.n_dmps):
            self.forcing_term[d] = np.dot(psi, self.w[d]) * x / np.sum(psi)
            self.ddy_no_coupling[d] = (
                self.alpha_y[d] * (self.beta_y[d] * (self.goal[d] - self.y_no_coupling[d])) / (tau ** 2)
                - self.alpha_y[d] * (self.dy_no_coupling[d]) / tau
                - self.alpha_y[d] * self.beta_y[d] * (self.goal[d] - self.y0[d]) * x / (tau ** 2)
                + self.alpha_y[d] * self.beta_y[d] * self.forcing_term[d] / (tau ** 2)
            )

            self.dy_no_coupling[d] += self.ddy_no_coupling[d] * sampT
            self.y_no_coupling[d] += self.dy_no_coupling[d] * sampT

    def gen_coupling_term(self):
        if self.method == 'CBF':
            cbf  = []
            dcbf = []

            # Small helpers to reduce feature envy / duplicated logic.
            sampT = getattr(self.params, 'sampT', 0.008)
            predicted_center = self.state[:3] + self.state[3:6] * sampT
            predicted_ori = self.state[6:9]
            
            for robot_idx, robot in enumerate(self.robot_envelopes):
                robot.center = predicted_center
                robot.ori = predicted_ori
                # robot.bx = np.array([np.cos(robot.ori[2])*np.cos(robot.ori[1]), np.sin(robot.ori[2])*np.cos(robot.ori[1]), -np.sin(robot.ori[1])])
                robot.save = True
                for obstacle_idx, obstacle in enumerate(self.obstacle_envelopes):
                    robot.iniSol = self.DCOL_ini_sol_list[robot_idx*len(self.obstacle_envelopes) + obstacle_idx]
                    robot = self.signed_distance_func.set_sdf_info(robot=robot, obstacle=obstacle)
                    
                    self.DCOL_ini_sol_list[robot_idx*len(self.obstacle_envelopes) + obstacle_idx] = self.signed_distance_func.iniSol
                    
                    # robot.iniSol = self.signed_distance_func.iniSol
                    # obstacle.iniSol = self.signed_distance_func.iniSol
                    cbf.append(self.cbf())
                    dcbf.append(self.dcbf())
            print("CBF : ", cbf)
            qp_constraints = self.create_constraints(u_ref=np.zeros((6, 1)), cbf=cbf, dcbf=dcbf)
            coupling = self.ctrl_qp(qp_constraints)
        return coupling
    
    def tau_tuning(self):
        cbf_value = self.cbf(self, self.state.squeeze())[0]
        distance  = math.sqrt((cbf_value + 1) * self.ob.radius_x**2)
        tau = self.tau / np.sqrt(1 - self.r0 / distance)

        if tau > self.tau_max or math.isnan(tau):
            tau = self.tau_max
            self.tua_max_counter += 1

        # make tau smoother
        if self.last_tau - tau > 0.5:
            tau = self.last_tau - 0.5

        # restrict tau >= 1
        if tau < 1:
            tau = 1
        
        self.last_tau = tau

        if self.tua_max_counter > 125*6:
            self.ob.center_x = 10000.0
            self.ob.center_y = 10000.0
            self.ob.center_z = 10000.0
        # print(f"Current tau is {tau}")

        return tau
    
    def update_obstacle_position(self):
        self.ob.center_x = self.ob.center_x + self.ob.velocity_x * self.params.sampT
        self.ob.center_y = self.ob.center_y + self.ob.velocity_y * self.params.sampT
        self.ob.center_z = self.ob.center_z + self.ob.velocity_z * self.params.sampT
        # print(f"Obstacle at ({self.ob.center_x}, {self.ob.center_y})")
        self.ob_centers.append([self.ob.center_x, self.ob.center_y, self.ob.center_z])

def skew(norm_vec):
    vector = np.zeros((3, 3))
    vector[0, 1] = -norm_vec[2]
    vector[0, 2] =  norm_vec[1]
    vector[1, 0] =  norm_vec[2]
    vector[1, 2] = -norm_vec[0]
    vector[2, 0] = -norm_vec[1]
    vector[2, 1] =  norm_vec[0]
    return vector 