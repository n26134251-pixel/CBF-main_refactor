from casadi import *
import numpy as np
import time
from utils.math import euler_to_rot, get_rotation_matrix

class DCOL_PARAMS():
    robot_g1 = None
    robot_g2 = None
    robot_g3 = None
    robot_g4 = None
    robot_g5 = None
    robot_g6 = None
    obstacle_g1 = None
    obstacle_g2 = None
    obstacle_g3 = None
    obstacle_g4 =None
    obstacle_g5 = None
    obstacle_g6 = None

class SDF_CBF():

    # ----------------------------
    # Dispatch tables (remove simulated polymorphism)
    # ----------------------------
    _ROBOT_DISPATCH = {
        "Capsule": "_robot_capsule",
        "Semi_Capsule": "_robot_semi_capsule_or_bowl",
        "Bowl": "_robot_semi_capsule_or_bowl",
        "Cylinder": "_robot_cylinder_or_cup",
        "Cup": "_robot_cylinder_or_cup",
    }

    _OBSTACLE_DISPATCH = {
        "Capsule": "_obstacle_capsule",
        "Cylinder": "_obstacle_cylinder",
        "Bowl": "_obstacle_bowl",
        "Cup": "_obstacle_cup",
    }

    _DSDF_DISPATCH = {
        "Capsule": "_dsdf_capsule",
        "Semi_Capsule": "_dsdf_semi_capsule",
        "Cylinder": "_dsdf_cylinder",
    }

    # "Polymorphic" (strategy/dispatch) extraction of IPOPT constraint multipliers.
    # Keeps legacy shapes/return forms but removes the if/elif chain in DCOL().
    _LAM_EXTRACT_DISPATCH = {
        "Capsule": lambda lam_full: lam_full[0],
        "Polytope": lambda lam_full: lam_full[:6],
        "Semi_Capsule": lambda lam_full: lam_full[:2],
        "Cylinder": lambda lam_full: lam_full[:3],
    }


    def __init__(self):
        self.x = SX.sym('x', 3)
        self.alpha = SX.sym('alpha')
        self.gamma1 = SX.sym('gamma1')
        self.gamma2 = SX.sym('gamma2')
        self.ubg = 1.5 # 0.5
        # self.ubg = 10.0 # 0.5
        # self.ubg = 100.0 # 0.5
        self.ubg_alpha = 15
        self.lbg = 0
        self.iniSol = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.dcol_params = DCOL_PARAMS()
        # self.dcol_params = []
        self.sampT = 0.008
        self.center1 = 0
        self.center2 = 0
    
    def create_constraint(self, robot, obstacle):
        """Build collision-avoidance constraint functions for the given robot/obstacle."""
        self.robot_type = robot.type
        self.obstacle_type = obstacle.type

        robot_handler = self._ROBOT_DISPATCH.get(self.robot_type)
        if robot_handler is None:
            raise ValueError(f"Unsupported robot type: {self.robot_type}")
        getattr(self, robot_handler)(robot)

        obstacle_handler = self._OBSTACLE_DISPATCH.get(self.obstacle_type)
        if obstacle_handler is None:
            raise ValueError(f"Unsupported obstacle type: {self.obstacle_type}")
        getattr(self, obstacle_handler)(obstacle)

    # ----------------------------
    # Robot constraint builders
    # ----------------------------
    def _robot_capsule(self, robot):
        # Robot Capsule
        alp = robot.ori[0]
        bet = robot.ori[1]
        gam = robot.ori[2]
        rot = euler_to_rot(alp, bet, gam)
        self._cnt = getattr(self, "_cnt", 0)
        self._cnt += 1
        self.bx     = robot.ini_Rot @ rot @ robot.bx / np.linalg.norm(robot.bx)
        self.center = robot.center + rot @ robot.center_bias
        if self._cnt % robot.obs == 0:
            robot.orientations.append(self.bx)
            robot.centers.append(self.center)
        self.ori    = robot.ori
        radius = robot.radius
        length = robot.length

        gamma = self.gamma1
        self.dcol_params.robot_g1 = self.alpha * radius - norm_2(self.x - self.center - gamma * self.bx)
        self.dcol_params.robot_g2 = self.alpha * length/2 - gamma
        self.dcol_params.robot_g3 = gamma + self.alpha * length/2
        self.robot_g = vertcat(self.dcol_params.robot_g1, self.dcol_params.robot_g2, self.dcol_params.robot_g3)

    def _robot_semi_capsule_or_bowl(self, robot):
        # Robot Semi_Capsule / Bowl
        alp = robot.ori[0]
        bet = robot.ori[1]
        gam = robot.ori[2]
        rot = euler_to_rot(alp, bet, gam)
        self._cnt = getattr(self, "_cnt", 0)
        self._cnt += 1
        self.rot = robot.ini_Rot @ rot
        self.bx     = rot @ robot.ini_Rot @ robot.bx / np.linalg.norm(robot.bx)
        self.center = robot.center + rot @ robot.center_bias
        if robot.save:  # self._cnt % robot.obs == 0:
            robot.rots1.append(self.rot)
            robot.orientations1.append(self.bx)
            robot.centers1.append(self.center)
            self.center1 = self.center
            robot.save = False
        self.ori    = robot.ori
        radius = robot.radius
        self.length = robot.length

        gamma = self.gamma1
        self.dcol_params.robot_g1 = self.alpha * radius - norm_2(self.x - self.center - gamma * self.bx)
        # self.dcol_params.robot_g2 = mtimes((self.x - self.center + self.alpha * self.length/2 * self.bx).T, self.bx)
        self.dcol_params.robot_g2 = -(mtimes((self.x - self.center - self.alpha * self.length/2 * self.bx).T, self.bx))
        self.dcol_params.robot_g3 = self.alpha * self.length/2 - gamma
        self.dcol_params.robot_g4 = gamma + self.alpha * self.length/2
        self.robot_g = vertcat(
            self.dcol_params.robot_g1,
            self.dcol_params.robot_g2,
            self.dcol_params.robot_g3,
            self.dcol_params.robot_g4,
        )

    def _robot_cylinder_or_cup(self, robot):
        # Robot Cylinder / Cup
        alp = robot.ori[0]
        bet = robot.ori[1]
        gam = robot.ori[2]
        rot = euler_to_rot(alp, bet, gam)
        self._cnt = getattr(self, "_cnt", 0)
        self._cnt += 1
        self.rot = robot.ini_Rot @ rot
        self.bx     = rot @ robot.ini_Rot @ robot.bx / np.linalg.norm(robot.bx)
        self.center = robot.center + rot @ robot.center_bias
        if robot.save:  # self._cnt % robot.obs == 0:
            if robot.type == "Cylinder":
                robot.rots2.append(self.rot)
                robot.orientations2.append(self.bx)
                robot.centers2.append(self.center)
                self.center2 = self.center
                robot.save = False
            if robot.type == "Cup":
                # robot.rots3.append(self.rot)
                robot.orientations3.append(self.bx)
                robot.centers3.append(self.center)
                # self.center3 = self.center
                robot.save = False
        self.ori    = robot.ori
        # radius = robot.radius
        self.length = robot.length
        if self.robot_type == "Cylinder":
            radius = robot.radius
        else:
            radius = robot.radius_max

        gamma = self.gamma1
        self.dcol_params.robot_g1 = self.alpha * radius - norm_2(self.x - self.center - gamma * self.bx)
        self.dcol_params.robot_g2 = mtimes((self.x - self.center + self.alpha * self.length/2 * self.bx).T, self.bx)
        self.dcol_params.robot_g3 = -(mtimes((self.x - self.center - self.alpha * self.length/2 * self.bx).T, self.bx))
        self.dcol_params.robot_g4 = self.alpha * self.length/2 - gamma
        self.dcol_params.robot_g5 = gamma + self.alpha * self.length/2
        self.robot_g = vertcat(
            self.dcol_params.robot_g1,
            self.dcol_params.robot_g2,
            self.dcol_params.robot_g3,
            self.dcol_params.robot_g4,
            self.dcol_params.robot_g5,
        )

    # ----------------------------
    # Obstacle constraint builders
    # ----------------------------
    def _obstacle_capsule(self, obstacle):
        bx = obstacle.bx / np.linalg.norm(obstacle.bx)
        center = obstacle.center
        radius = obstacle.radius * obstacle.safe_dis
        length = obstacle.length * obstacle.safe_dis

        gamma = self.gamma2
        self.dcol_params.obstacle_g1 = radius - norm_2(self.x - center - gamma * bx)
        self.dcol_params.obstacle_g2 = length/2 - gamma
        self.dcol_params.obstacle_g3 = gamma + length/2
        self.obstacle_g = vertcat(self.dcol_params.obstacle_g1, self.dcol_params.obstacle_g2, self.dcol_params.obstacle_g3)

    def _obstacle_cylinder(self, obstacle):
        bx = obstacle.bx / np.linalg.norm(obstacle.bx)
        center = obstacle.center
        radius = obstacle.radius * obstacle.safe_dis
        length = obstacle.length * obstacle.safe_dis

        gamma = self.gamma2
        self.dcol_params.obstacle_g1 = radius - norm_2(self.x - center - gamma * bx)
        self.dcol_params.obstacle_g2 = length/2 - gamma
        self.dcol_params.obstacle_g3 = gamma + length/2
        self.dcol_params.obstacle_g4 = mtimes((self.x - center + length/2 * bx).T, bx)
        self.dcol_params.obstacle_g5 = -(mtimes((self.x - center - length/2 * bx).T, bx))
        self.obstacle_g = vertcat(
            self.dcol_params.obstacle_g1,
            self.dcol_params.obstacle_g2,
            self.dcol_params.obstacle_g3,
            self.dcol_params.obstacle_g4,
            self.dcol_params.obstacle_g5,
        )

    def _obstacle_bowl(self, obstacle):
        bx  = obstacle.bx / np.linalg.norm(obstacle.bx)
        center = obstacle.center
        U = obstacle.U
        Q = obstacle.Q

        self.dcol_params.obstacle_g1 = 1 - norm_2(U @ Q.T @ (self.x - center))
        self.dcol_params.obstacle_g2 = - dot(bx, (self.x - center))
        self.obstacle_g = vertcat(self.dcol_params.obstacle_g1, self.dcol_params.obstacle_g2)

    def _obstacle_cup(self, obstacle):
        bx = obstacle.bx / np.linalg.norm(obstacle.bx)
        center = obstacle.center
        gamma = self.gamma2
        length = obstacle.length * obstacle.safe_dis
        radius = (gamma*(obstacle.radius_max - obstacle.radius_min)/length + (obstacle.radius_max + obstacle.radius_min)/2) * obstacle.safe_dis

        self.dcol_params.obstacle_g1 = radius - norm_2(self.x - center - gamma * bx)
        self.dcol_params.obstacle_g2 = length/2 - gamma
        self.dcol_params.obstacle_g3 = gamma + length/2
        self.dcol_params.obstacle_g4 = mtimes((self.x - center + length/2 * bx).T, bx)
        self.dcol_params.obstacle_g5 = -(mtimes((self.x - center - length/2 * bx).T, bx))
        self.obstacle_g = vertcat(
            self.dcol_params.obstacle_g1,
            self.dcol_params.obstacle_g2,
            self.dcol_params.obstacle_g3,
            self.dcol_params.obstacle_g4,
            self.dcol_params.obstacle_g5,
        )

    def DCOL(self, iniSol=[0.0]*6):
        Var = vertcat(self.x, self.alpha, self.gamma1, self.gamma2)
        g   = vertcat(self.robot_g, self.obstacle_g, self.alpha)

        ubg     = [self.ubg] * g.shape[0]
        ubg[-1] = self.ubg_alpha
        lbg     = [self.lbg] * g.shape[0]
        
        nlp = {'x': Var, 'f': self.alpha, 'g': g}
        S = nlpsol('S', 'ipopt', nlp, {'print_time': False, 'ipopt.print_level': 0})
        result = S(x0=iniSol, lbg=lbg, ubg=ubg)
        # print(result)
    
        self.x_value     = result['x'].full()[:3]
        self.gamma_value = result['x'].full()[4]
        self.alpha_value = result['f'].full().item()
        self.iniSol      = result['x'].full().T
        self.lam_value = self._extract_lam_value(result['lam_g'].full())


    def _extract_lam_value(self, lam_full):
        """Extract the relevant Lagrange multipliers for the current robot type.

        Uses a strategy/dispatch table to avoid if/elif chains.
        Returns the extracted view (keeps legacy shapes/indices).
        """
        extractor = self._LAM_EXTRACT_DISPATCH.get(self.robot_type)
        if extractor is None:
            # Fallback: keep everything so callers can still debug unknown types.
            return lam_full
        return extractor(lam_full)
        

    def set_sdf_info(self, robot, obstacle):
        self.create_constraint(robot, obstacle)
        self.DCOL(robot.iniSol)
        return robot
        # self.DCOL(obstacle.iniSol)

    
    def SDF(self):
        return (self.alpha_value - 1)
    

    def dSDF(self):
        """Compute derivative of SDF wrt robot state (dispatch by robot_type)."""
        handler_name = self._DSDF_DISPATCH.get(self.robot_type)
        if handler_name is None:
            raise ValueError(f"Unsupported robot_type for dSDF: {self.robot_type!r}")
        return getattr(self, handler_name)()

    def _dsdf_capsule(self):
        x   = self.x_value
        b   = self.bx
        r   = self.center
        gam = self.gamma_value
        alpha = self.alpha_value
        lam   = self.lam_value
        
        self.ori_alpha = self.ori[0]
        self.ori_beta  = self.ori[1]
        self.ori_gamma = self.ori[2]
        
        t1 = (x[0] - (r[0] + (gam*b[0]))) 
        t2 = (x[1] - (r[1] + (gam*b[1])))
        t3 = (x[2] - (r[2] + (gam*b[2])))
        t4 = sqrt(t1**2 + t2**2 + t3**2)
        t5 = lam/(alpha*t4)
        
        dLdr = np.array([-t1*t5, -t2*t5, -t3*t5])
        drdp = np.array([[1.0, 0.0, 0.0, self.sampT,        0.0,        0.0], \
                        [0.0, 1.0, 0.0,        0.0, self.sampT,        0.0], \
                        [0.0, 0.0, 1.0,        0.0,        0.0, self.sampT]])
        self.dsdf_1 = -dLdr.T @ drdp
        # print("dsdf_1:", self.dsdf_1.shape)
        
        dLdb   = np.array([gam*t1*t5, gam*t2*t5, gam*t3*t5]) #3*1
        dbdori = np.array([[-np.sin(self.ori_alpha)*np.cos(self.ori_beta), -np.cos(self.ori_alpha)*np.sin(self.ori_beta), 0], \
                           [ np.cos(self.ori_alpha)*np.cos(self.ori_beta), -np.sin(self.ori_alpha)*np.sin(self.ori_beta), 0], \
                           [                                            0, -np.cos(self.ori_beta),                        1e-6]])
        # M_a = np.concatenate((np.eye(3), self.sampT*np.eye(3)), axis=1) #左上 3*6 
        # M_b = np.concatenate((M_a, np.zeros((3, 6))))   #左 6*6
        # M_c = np.concatenate((np.zeros((3, 3)), M_ori)) #右 6*3
        # drdp = np.concatenate((M_b, M_c), axis=1) # 6*9
        self.dsdf_2 = dLdb.T @ dbdori # 1*3
        # print("dsdf_2:", self.dsdf_2.shape)
        
        self.dsdf = np.concatenate((self.dsdf_1, self.dsdf_2), axis=1) # 1*9

        return self.dsdf

    def _dsdf_semi_capsule(self):
        x   = self.x_value
        b   = self.bx
        r   = self.center
        gam = self.gamma_value
        alpha = self.alpha_value
        lam   = self.lam_value
        L = self.length
        
        self.ori_alpha = self.ori[0]
        self.ori_beta  = self.ori[1]
        self.ori_gamma = self.ori[2]
        
        # print(lam)
        t1 = (x[0] - (r[0] + (gam*b[0]))) 
        t2 = (x[1] - (r[1] + (gam*b[1])))
        t3 = (x[2] - (r[2] + (gam*b[2])))
        t4 = sqrt(t1**2 + t2**2 + t3**2)
        t5 = lam[0]/(alpha*t4)
        t6 = x[0] - r[0] - alpha*L*b[0]
        t7 = x[1] - r[1] - alpha*L*b[1]
        t8 = x[2] - r[2] - alpha*L*b[2]
        t9 = -x[0] + r[0] + alpha*L*b[0]
        t10 = -x[1] + r[1] + alpha*L*b[1]
        t11 = -x[2] + r[2] + alpha*L*b[2]
        # dLdr = np.array([t1*t5 - lam[1]*b[0], t2*t5 - lam[1]*b[1], t3*t5 - lam[1]*b[2]]) #3*1
        dLdr = np.array([t1*t5 + lam[1]*b[0], t2*t5 + lam[1]*b[1], t3*t5 + lam[1]*b[2]]) #3*1
        # print(dLdr.shape)
        drdp = np.array([[1.0, 0.0, 0.0, self.sampT,        0.0,        0.0], \
                        [0.0, 1.0, 0.0,        0.0, self.sampT,        0.0], \
                        [0.0, 0.0, 1.0,        0.0,        0.0, self.sampT]])
        self.dsdf_1 = dLdr.T @ drdp
        # dLdb = np.array([gam*t1*t5 + lam[1]*t6, gam*t2*t5 + lam[1]*t7, gam*t3*t5 + lam[1]*t8]) #3*1
        dLdb = np.array([gam*t1*t5 + lam[1]*t9, gam*t2*t5 + lam[1]*t10, gam*t3*t5 + lam[1]*t11]) #3*1
        dbdori = np.array([[-np.sin(self.ori_alpha)*np.cos(self.ori_beta), -np.cos(self.ori_alpha)*np.sin(self.ori_beta), 0], \
                           [ np.cos(self.ori_alpha)*np.cos(self.ori_beta), -np.sin(self.ori_alpha)*np.sin(self.ori_beta), 0], \
                           [                                            0, -np.cos(self.ori_beta),                        1e-6]])
        self.dsdf_2 = dLdb.T @ dbdori
        
        self.dsdf = np.concatenate((self.dsdf_1, self.dsdf_2), axis=1) # 1*9

        return self.dsdf

    def _dsdf_cylinder(self):
        x   = self.x_value
        b   = self.bx
        r   = self.center
        gam = self.gamma_value
        alpha = self.alpha_value
        lam   = self.lam_value
        L = self.length
        
        self.ori_alpha = self.ori[0]
        self.ori_beta  = self.ori[1]
        self.ori_gamma = self.ori[2]
        
        # print(lam)
        t1 = (x[0] - (r[0] + (gam*b[0]))) 
        t2 = (x[1] - (r[1] + (gam*b[1])))
        t3 = (x[2] - (r[2] + (gam*b[2])))
        t4 = sqrt(t1**2 + t2**2 + t3**2)
        t5 = lam[0]/(alpha*t4)
        t6 = x[0] - r[0] + alpha*L*b[0]
        t7 = x[1] - r[1] + alpha*L*b[1]
        t8 = x[2] - r[2] + alpha*L*b[2]
        t9 = -x[0] + r[0] + alpha*L*b[0]
        t10 = -x[1] + r[1] + alpha*L*b[1]
        t11 = -x[2] + r[2] + alpha*L*b[2]
        dLdr = np.array([t1*t5 - lam[1]*b[0] + lam[2]*b[0], t2*t5 - lam[1]*b[1] + lam[2]*b[1], t3*t5 - lam[1]*b[2] + lam[2]*b[2]]) #3*1
        # print(dLdr.shape)
        drdp = np.array([[1.0, 0.0, 0.0, self.sampT,        0.0,        0.0], \
                        [0.0, 1.0, 0.0,        0.0, self.sampT,        0.0], \
                        [0.0, 0.0, 1.0,        0.0,        0.0, self.sampT]])
        self.dsdf_1 = dLdr.T @ drdp
        dLdb = np.array([gam*t1*t5 + lam[1]*t6 + lam[2]*t9, gam*t2*t5 + lam[1]*t7 + lam[2]*t10, gam*t3*t5 + lam[1]*t8 + lam[2]*t11]) #3*1
        dbdori = np.array([[-np.sin(self.ori_alpha)*np.cos(self.ori_beta), -np.cos(self.ori_alpha)*np.sin(self.ori_beta), 0], \
                           [ np.cos(self.ori_alpha)*np.cos(self.ori_beta), -np.sin(self.ori_alpha)*np.sin(self.ori_beta), 0], \
                           [                                            0, -np.cos(self.ori_beta),                        1e-6]])
        self.dsdf_2 = dLdb.T @ dbdori
        
        self.dsdf = np.concatenate((self.dsdf_1, self.dsdf_2), axis=1) # 1*9

        return self.dsdf

    
if __name__ =="__main__": 
    pass
