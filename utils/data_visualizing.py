import os
import numpy as np
import json
import pickle
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation
from tqdm import tqdm
import imageio
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


class State_Record():
    def __init__(self):
        self.sampT = 0.008
        self.y_demo = None
        self.dy_demo = None
        self.ddy_demo = None
        self.y_reproduce = None
        self.dy_reproduce = None
        self.ddy_reproduce = None
        self.bx_reproduce = None

        self.Bs = None
        self.dBs = None
        self.Vs = None

        self.taus = None
        self.coupling_terms = None
        self.ob_centers = None
        self.method = None

        self.obstacle_envelopes = None
        self.robot_envelopes = None

    def save_to_file(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load_from_file(filename):
        with open(filename, 'rb') as f:
            obj = pickle.load(f)
        return obj

    # def save_to_file(self, filename):
    #     data = {
    #         'y_demo': self.y_demo.tolist() if self.y_demo is not None else None,
    #         'dy_demo': self.dy_demo.tolist() if self.dy_demo is not None else None,
    #         'ddy_demo': self.ddy_demo.tolist() if self.ddy_demo is not None else None,
    #         'y_reproduce': self.y_reproduce.tolist() if self.y_reproduce is not None else None,
    #         'dy_reproduce': self.dy_reproduce.tolist() if self.dy_reproduce is not None else None,
    #         'ddy_reproduce': self.ddy_reproduce.tolist() if self.ddy_reproduce is not None else None,
    #         'Bs': self.Bs.tolist() if self.Bs is not None else None,
    #         'taus': self.taus.tolist() if self.taus is not None else None,
    #         'coupling_terms': self.coupling_terms.tolist() if self.coupling_terms is not None else None,
    #         'ob_centers' : self.ob_centers.tolist() if self.ob_centers is not None else None
    #     }
    #     with open(filename, 'w') as f:
    #         json.dump(data, f)

    # @classmethod
    # def load_from_file(cls, filename):
    #     record = cls()
    #     with open(filename, 'r') as f:
    #         data = json.load(f)
    #         record.y_demo = np.array(data['y_demo'])
    #         record.dy_demo = np.array(data['dy_demo'])
    #         record.ddy_demo = np.array(data['ddy_demo'])
    #         record.y_reproduce = np.array(data['y_reproduce'])
    #         record.dy_reproduce = np.array(data['dy_reproduce'])
    #         record.ddy_reproduce = np.array(data['ddy_reproduce'])
    #         record.Bs = np.array(data['Bs'])
    #         record.taus = np.array(data['taus'])
    #         record.coupling_terms = np.array(data['coupling_terms'])
    #         record.ob_centers = np.array(data['ob_centers'])
    #     return record
def euler_to_rot(alp, bet, gam):
    cx = np.cos(gam); sx = np.sin(gam)
    cy = np.cos(bet); sy = np.sin(bet)
    cz = np.cos(alp); sz = np.sin(alp)
    rot = np.array([
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy,     cy * sx,                cy * cx]
    ])
    return rot

def get_rotation_matrix(bx):
    bx = bx / np.linalg.norm(bx)
    if np.isclose(bx[0], 0) and np.isclose(bx[1], 0):  # If bx is close to z-axis
        v = np.array([1, 0, 0])
    else:
        v = np.array([0, 0, 1])
    
    by = np.cross(v, bx)
    by = by / np.linalg.norm(by)
    bz = np.cross(bx, by)

    Q = np.column_stack((bx, by, bz))
    return Q

def draw_demo(record):
    tt_demo = np.linspace(0, record.y_demo.shape[0]*0.008, int(record.y_demo.shape[0]))

    fig_p, ax_p = plt.subplots(3, 1)
    plt.tight_layout()
    fig_v, ax_v = plt.subplots(3, 1)
    plt.tight_layout()
    fig_a, ax_a = plt.subplots(3, 1)
    plt.tight_layout()
    axis = ['x', 'y', 'z']
    fontsize = 20
    for i in range(3):
        ax_p[i].plot(tt_demo, record.y_demo[:,i], 'b', label='demo trajectory')
        ax_p[i].legend(fontsize=fontsize)
        ax_p[i].grid()
        ax_p[i].set_title('Position (m)', fontsize=fontsize)
        ax_p[i].set_xlabel('time (s)', fontsize=fontsize)
        ax_p[i].set_ylabel(axis[i], fontsize=fontsize)
        ax_p[i].tick_params(axis='both', which='major', labelsize=fontsize)

        ax_v[i].plot(tt_demo, record.dy_demo[:,i], 'b', label='demo trajectory')
        ax_v[i].legend(fontsize=fontsize)
        ax_v[i].grid()
        ax_v[i].set_title('Velocity (m/s)', fontsize=fontsize)
        ax_v[i].set_xlabel('time (s)', fontsize=fontsize)
        ax_v[i].set_ylabel(axis[i], fontsize=fontsize)
        ax_v[i].tick_params(axis='both', which='major', labelsize=fontsize)

        ax_a[i].plot(tt_demo, record.ddy_demo[:,i], 'b', label='demo trajectory')
        ax_a[i].legend(fontsize=fontsize)
        ax_a[i].grid()
        ax_a[i].set_title('Acceleration (m/s^2)', fontsize=fontsize)
        ax_a[i].set_xlabel('time (s)', fontsize=fontsize)
        ax_a[i].set_ylabel(axis[i], fontsize=fontsize)
        ax_a[i].tick_params(axis='both', which='major', labelsize=fontsize)

    folder_name = "./data/simulation/Demo_Trajectory"
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)

    fig_p.set_size_inches(1920/fig_p.dpi, 1080/fig_p.dpi)
    fig_v.set_size_inches(1920/fig_v.dpi, 1080/fig_v.dpi)
    fig_a.set_size_inches(1920/fig_a.dpi, 1080/fig_a.dpi)

    fig_p.savefig('./data/simulation/Demo_Trajectory/Pos.png')
    fig_v.savefig('./data/simulation/Demo_Trajectory/Vel.png')
    fig_a.savefig('./data/simulation/Demo_Trajectory/Acc.png')
    # plt.show()

def min_distance_to_point(points, target_point):
    points = np.array(points)
    target_point = np.array(target_point)
    distances = np.linalg.norm(points - target_point, axis=1)
    return np.min(distances)

def min_distance_to_obstacle(points, obstacles):
    points = np.array(points)
    obstacles = np.array(obstacles)
    distances = np.linalg.norm(points - obstacles, axis=1)
    return np.min(distances)

def min_distance_to_line(points, line_start, line_end):
    points = np.array(points)
    line_start = np.array(line_start)
    line_end = np.array(line_end)
    line_vector = line_end - line_start
    point_vectors = points - line_start
    t = np.dot(point_vectors, line_vector) / np.dot(line_vector, line_vector)
    projection = line_start + np.outer(t, line_vector)
    distances = np.linalg.norm(points - projection, axis=1)
    return np.min(distances)

def distance_to_line(points, line_start, line_end):
    points = np.array(points)
    line_start = np.array(line_start)
    line_end = np.array(line_end)
    line_vector = line_end - line_start
    point_vectors = points - line_start
    t = np.dot(point_vectors, line_vector) / np.dot(line_vector, line_vector)
    projection = line_start + np.outer(t, line_vector)
    distances = np.linalg.norm(points - projection, axis=1)
    return distances

def avg_min_distance_to_line(points, line_start, line_end):
    points = np.array(points)
    line_start = np.array(line_start)
    line_end = np.array(line_end)
    line_vector = line_end - line_start
    point_vectors = points - line_start
    t = np.dot(point_vectors, line_vector) / np.dot(line_vector, line_vector)
    projection = line_start + np.outer(t, line_vector)
    distances = np.linalg.norm(points - projection, axis=1)
    return np.mean(distances)

def draw_Shpere(ax, center, sphere_radius, color, alpha):
    u, v = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
    x = sphere_radius * np.cos(u) * np.sin(v) + center[0]
    y = sphere_radius * np.sin(u) * np.sin(v) + center[1]
    z = sphere_radius * np.cos(v) + center[2]
    ax.plot_surface(x, y, z, color=color, alpha=alpha)  

## Ellipsoid
def draw_Ellipsoid(ax, center, ellipsoid_U, ellipsoid_Q, ratio, color, alpha, hemisphere='full'):
    points = get_ellipsoid_shape(center, ellipsoid_U, ellipsoid_Q, ratio, hemisphere)
    ax.plot_surface(points[0], points[1], points[2], color=color, alpha=alpha, edgecolor='none')

def get_ellipsoid_shape(center, ellipsoid_U, ellipsoid_Q, ratio, hemisphere):
    u = np.linspace(0,  2*np.pi, 30)
    # u = np.linspace(np.pi,  2*np.pi, 30)
    # u = np.linspace(0, np.pi, 30)
    if hemisphere == 'top':
        v = np.linspace(0, np.pi / 2, 30)
    elif hemisphere == 'bottom':
        v = np.linspace(np.pi / 2, np.pi, 30)
    else: 
        v = np.linspace(0, np.pi, 30)

    x_grid = 1/ellipsoid_U[0, 0] * np.outer(np.cos(u), np.sin(v)) * ratio
    y_grid = 1/ellipsoid_U[1, 1] * np.outer(np.sin(u), np.sin(v)) * ratio
    z_grid = 1/ellipsoid_U[2, 2] * np.outer(np.ones(np.size(u)), np.cos(v)) * ratio

    points = np.vstack((x_grid.flatten(), y_grid.flatten(), z_grid.flatten()))

    rotated_points = ellipsoid_Q @ points

    x_grid = rotated_points[0].reshape(x_grid.shape)
    y_grid = rotated_points[1].reshape(y_grid.shape)
    z_grid = rotated_points[2].reshape(z_grid.shape)

    x_grid += center[0]
    y_grid += center[1]
    z_grid += center[2]
    
    return x_grid, y_grid, z_grid

## Capsule
def draw_Capsule(ax, center, capsule_radius, capsule_L, capsule_b, ratio, color, alpha, rot=None):
    point = get_capsule_shape(center, capsule_radius, capsule_L, capsule_b, ratio, rot)
    ax.plot_wireframe(point[0], point[1], point[2], color=color, alpha=alpha)
    ax.plot_wireframe(point[3], point[4], point[5], color=color, alpha=alpha)
    ax.plot_wireframe(point[6], point[7], point[8], color=color, alpha=alpha)

def draw_Semi_Capsule(ax, center, capsule_radius, capsule_L, capsule_b, ratio, color, alpha, rot=None):
    point = get_capsule_shape(center, capsule_radius, capsule_L, capsule_b, ratio, rot)
    point2 = get_cylinder_shape(center, capsule_radius, capsule_L, capsule_b, ratio, rot)
    if capsule_L == 0:
        ax.plot_wireframe(point[3], point[4], point[5], color=color, alpha=alpha)
        ax.plot_wireframe(point2[3], point2[4], point2[5], color=color, alpha=alpha)
    ax.plot_wireframe(point[0], point[1], point[2], color=color, alpha=alpha)
    ax.plot_wireframe(point2[3], point2[4], point2[5], color=color, alpha=alpha)
    ax.plot_wireframe(point[6], point[7], point[8], color=color, alpha=alpha)

def get_capsule_shape(center, capsule_radius, capsule_L, capsule_b, ratio, rot):

    u = np.linspace(0, np.pi, 50)
    v = np.linspace(0, np.pi, 50)

    capsule_radius *= ratio
    capsule_L      *= ratio

    y_top = capsule_radius * np.outer(np.cos(u), np.sin(v)) 
    x_top = capsule_radius * (np.outer(np.sin(u), np.sin(v))) + capsule_L/2 
    z_top = capsule_radius * (np.outer(np.ones(np.size(u)), np.cos(v)))
    y_bottom = capsule_radius * np.outer(np.cos(u), np.sin(v))  
    x_bottom = -capsule_radius * (np.outer(np.sin(u), np.sin(v))) - capsule_L/2 
    z_bottom = capsule_radius * (np.outer(np.ones(np.size(u)), np.cos(v)))

    x_body = np.linspace(-capsule_L/2, capsule_L/2, 50)
    theta_body = np.linspace(0, 2 * np.pi, 50)
    theta_body_grid, x_body_grid = np.meshgrid(theta_body, x_body)
    y_body = capsule_radius * np.cos(theta_body_grid)
    z_body = capsule_radius * np.sin(theta_body_grid)
    x_body = x_body_grid

    #rotate
    rotation_matrix = get_rotation_matrix(capsule_b)
    # rotation_matrix = rot
    
    points = np.vstack((x_top.flatten(), y_top.flatten(), z_top.flatten()))
    rotated_points = rotation_matrix @ points
    x_top = rotated_points[0].reshape(x_top.shape)
    y_top = rotated_points[1].reshape(y_top.shape)
    z_top = rotated_points[2].reshape(z_top.shape)

    points = np.vstack((x_body.flatten(), y_body.flatten(), z_body.flatten()))
    rotated_points = rotation_matrix @ points
    x_body = rotated_points[0].reshape(x_body.shape)
    y_body = rotated_points[1].reshape(y_body.shape)
    z_body = rotated_points[2].reshape(z_body.shape)

    points = np.vstack((x_bottom.flatten(), y_bottom.flatten(), z_bottom.flatten()))
    rotated_points = rotation_matrix @ points
    x_bottom = rotated_points[0].reshape(x_bottom.shape)
    y_bottom = rotated_points[1].reshape(y_bottom.shape)
    z_bottom = rotated_points[2].reshape(z_bottom.shape)
    # Translate to center
    x_top += center[0]
    y_top += center[1]
    z_top += center[2]
    x_bottom += center[0]
    y_bottom += center[1]
    z_bottom += center[2]
    x_body += center[0]
    y_body += center[1]
    z_body += center[2]

    return x_top, y_top, z_top, x_bottom, y_bottom, z_bottom, x_body, y_body, z_body

## Cylinder
def draw_Cylinder(ax, center, cylinder_radius, cylinder_L, cylinder_b, ratio, color, alpha, rot=None):
    point = get_cylinder_shape(center, cylinder_radius, cylinder_L, cylinder_b, ratio, rot)
    ax.plot_wireframe(point[0], point[1], point[2], color=color, alpha=alpha)
    ax.plot_wireframe(point[3], point[4], point[5], color=color, alpha=alpha)
    ax.plot_wireframe(point[6], point[7], point[8], color=color, alpha=alpha)

def draw_Cup(ax, center, length, radius_min, radius_max, bx, ratio, color, alpha):
    point = get_cup_shape(center, length, radius_min, radius_max, bx, ratio)
    ax.plot_wireframe(point[0], point[1], point[2], color=color, alpha=alpha)
    ax.plot_wireframe(point[3], point[4], point[5], color=color, alpha=alpha)
    ax.plot_wireframe(point[6], point[7], point[8], color=color, alpha=alpha)

def get_cylinder_shape(center, cylinder_radius, cylinder_L, cylinder_b, ratio, rot):
    # Create a mesh grid for a cylinder shape
    bx = cylinder_b / np.linalg.norm(cylinder_b)
    x = np.linspace(-cylinder_L/2, cylinder_L/2, 30)
    theta = np.linspace(0, 2 * np.pi, 30)
    r = np.linspace(0, cylinder_radius, 30)
    theta_grid, x_grid = np.meshgrid(theta, x)
    theta_grid, r_grid = np.meshgrid(theta, r)
    
    # Cylinder shape formula
    x_grid *= ratio
    y_grid = cylinder_radius * np.cos(theta_grid) * ratio
    z_grid = cylinder_radius * np.sin(theta_grid) * ratio

    y_bottom = r_grid * np.cos(theta_grid) * ratio
    z_bottom = r_grid * np.sin(theta_grid) * ratio
    x_bottom = (np.zeros_like(y_bottom) - cylinder_L/2) * ratio

    y_top = r_grid * np.cos(theta_grid) * ratio
    z_top = r_grid * np.sin(theta_grid) * ratio
    x_top = (np.zeros_like(y_top) + cylinder_L/2) * ratio

    # rotate
    rotation_matrix = get_rotation_matrix(bx)
    # rotation_matrix = rot
    # print(rotation_matrix)
    
    points = np.vstack((x_grid.flatten(), y_grid.flatten(), z_grid.flatten()))
    rotated_points = rotation_matrix @ points
    x_grid = rotated_points[0].reshape(x_grid.shape)
    y_grid = rotated_points[1].reshape(y_grid.shape)
    z_grid = rotated_points[2].reshape(z_grid.shape)

    points = np.vstack((x_bottom.flatten(), y_bottom.flatten(), z_bottom.flatten()))
    rotated_points = rotation_matrix @ points
    x_bottom = rotated_points[0].reshape(x_bottom.shape)
    y_bottom = rotated_points[1].reshape(y_bottom.shape)
    z_bottom = rotated_points[2].reshape(z_bottom.shape)

    points = np.vstack((x_top.flatten(), y_top.flatten(), z_top.flatten()))
    rotated_points = rotation_matrix @ points
    x_top = rotated_points[0].reshape(x_top.shape)
    y_top = rotated_points[1].reshape(y_top.shape)
    z_top = rotated_points[2].reshape(z_top.shape)

    # Translate to center
    x_grid   += center[0]
    y_grid   += center[1]
    z_grid   += center[2]
    x_bottom += center[0]
    y_bottom += center[1]
    z_bottom += center[2]
    x_top    += center[0]
    y_top    += center[1]
    z_top    += center[2]

    return x_grid, y_grid, z_grid, x_bottom, y_bottom, z_bottom, x_top, y_top, z_top

def get_cup_shape(center, length, radius_min, radius_max, bx, ratio):
    length *= ratio
    bx = bx / np.linalg.norm(bx)
    gamma = np.linspace(-length / 2, length / 2, 50) 
    theta = np.linspace(0, 2 * np.pi, 50)
    theta_grid, x_grid = np.meshgrid(theta, gamma)

    # 2. 根據您的公式計算隨高度變化的半徑
    # radius = (m * gamma + c) * scale
    slope = (radius_max - radius_min) / length
    intercept = (radius_max + radius_min) / 2
    radius_grid = (slope * x_grid + intercept) 
    # 使用動態半徑計算 y 和 z 座標
    y_grid = radius_grid * np.cos(theta_grid) * ratio
    z_grid = radius_grid * np.sin(theta_grid) * ratio
    
    # 3. 建立底部圓盤 (在 x = -length/2)
    radius_bottom_scaled = radius_min 
    r_cap = np.linspace(0, radius_bottom_scaled, 50)
    theta_cap_grid, r_cap_grid = np.meshgrid(theta, r_cap)
    y_bottom = r_cap_grid * np.cos(theta_cap_grid) * ratio
    z_bottom = r_cap_grid * np.sin(theta_cap_grid) * ratio
    x_bottom = np.full_like(y_bottom, -length / 2)  # 充滿 -length/2

    # 4. 建立頂部圓盤 (在 x = +length/2)
    radius_top_scaled = radius_max
    r_cap = np.linspace(0, radius_top_scaled, 50)
    theta_cap_grid, r_cap_grid = np.meshgrid(theta, r_cap)
    y_top = r_cap_grid * np.cos(theta_cap_grid) * ratio
    z_top = r_cap_grid * np.sin(theta_cap_grid) * ratio
    x_top = np.full_like(y_top, length / 2)  # 充滿 +length/2

    # 5. 旋轉所有點
    rotation_matrix = get_rotation_matrix(bx)
    
    # 旋轉側面
    points = np.vstack((x_grid.flatten(), y_grid.flatten(), z_grid.flatten()))
    rotated_points = rotation_matrix @ points
    x_grid = rotated_points[0].reshape(x_grid.shape)
    y_grid = rotated_points[1].reshape(y_grid.shape)
    z_grid = rotated_points[2].reshape(z_grid.shape)

    # 旋轉底部
    points_bottom = np.vstack((x_bottom.flatten(), y_bottom.flatten(), z_bottom.flatten()))
    rotated_points_bottom = rotation_matrix @ points_bottom
    x_bottom = rotated_points_bottom[0].reshape(x_bottom.shape)
    y_bottom = rotated_points_bottom[1].reshape(y_bottom.shape)
    z_bottom = rotated_points_bottom[2].reshape(z_bottom.shape)

    # 旋轉頂部
    points_top = np.vstack((x_top.flatten(), y_top.flatten(), z_top.flatten()))
    rotated_points_top = rotation_matrix @ points_top
    x_top = rotated_points_top[0].reshape(x_top.shape)
    y_top = rotated_points_top[1].reshape(y_top.shape)
    z_top = rotated_points_top[2].reshape(z_top.shape)

    # 6. 將所有點平移到最終中心位置
    x_grid += center[0]; y_grid += center[1]; z_grid += center[2]
    x_bottom += center[0]; y_bottom += center[1]; z_bottom += center[2]
    x_top += center[0]; y_top += center[1]; z_top += center[2]

    return x_grid, y_grid, z_grid, x_bottom, y_bottom, z_bottom, x_top, y_top, z_top

## Modified
# 畫 位置、速度、加速度圖
def draw_all_state_modified(records, filename=''):
    fig_p, ax_p = plt.subplots(3, 1)
    plt.tight_layout()
    fig_v, ax_v = plt.subplots(3, 1)
    plt.tight_layout()
    fig_a, ax_a = plt.subplots(3, 1)
    plt.tight_layout()
    axis = ['x', 'y', 'z']
    dash = [(1, 1), (2, 1), (2, 2), (3, 1)]
    colors = ['blue', 'g', 'r', 'orange']

    for j, record in enumerate(records):
        for i in range(3):
            tt_demo = np.linspace(0, record.y_demo.shape[0]*0.008, int(record.y_demo.shape[0]))
            tt_reproduce_P = np.linspace(0.0, record.y_reproduce.shape[0]*0.008, int(record.y_reproduce.shape[0]))
            tt_reproduce_V = np.linspace(0.0, record.dy_reproduce.shape[0]*0.008, int(record.dy_reproduce.shape[0]))
            tt_reproduce_A = np.linspace(0.0, record.ddy_reproduce.shape[0]*0.008, int(record.ddy_reproduce.shape[0]))
            
            if j == 0:
                ax_p[i].plot(tt_demo, record.y_demo[:,i], color='black', label=f'y_demo')
            ax_p[i].plot(tt_reproduce_P, record.y_reproduce[:,i], \
                         linestyle='--', label=record.method, dashes=dash[j], color=colors[j])
            ax_p[i].legend()
            ax_p[i].grid()
            ax_p[i].set_title('Position (m)')
            ax_p[i].set_xlabel('time (s)')
            ax_p[i].set_ylabel(axis[i])
            
            if j == 0:
                ax_v[i].plot(tt_demo, record.dy_demo[:,i], color='black', label=f'dy_demo')
            ax_v[i].plot(tt_reproduce_V, record.dy_reproduce[:,i], \
                         linestyle='--', label=record.method, dashes=dash[j], color=colors[j])
            ax_v[i].legend()
            ax_v[i].grid()
            ax_v[i].set_title('Velocity (m/s)')
            ax_v[i].set_xlabel('time (s)')
            ax_v[i].set_ylabel(axis[i])

            if j == 0:
                ax_a[i].plot(tt_demo, record.ddy_demo[:,i], color='black', label=f'ddy_demo')
            ax_a[i].plot(tt_reproduce_A, record.ddy_reproduce[:,i], \
                         linestyle='--', label=record.method, dashes=dash[j], color=colors[j])
            ax_a[i].legend()
            ax_a[i].grid()
            ax_a[i].set_title('Acceleration (m/s^2)')
            ax_a[i].set_xlabel('time (s)')
            ax_a[i].set_ylabel(axis[i])

    fig_p.set_size_inches(1920/fig_p.dpi, 1080/fig_p.dpi)
    fig_v.set_size_inches(1920/fig_v.dpi, 1080/fig_v.dpi)
    fig_a.set_size_inches(1920/fig_a.dpi, 1080/fig_a.dpi)

    directory = './simulation_result/' + filename + '/'
    os.makedirs(directory, exist_ok=True)

    fig_p.savefig(os.path.join('./simulation_result/' + filename + '/' + filename + 'Pos.svg'))
    fig_p.savefig(os.path.join('./simulation_result/' + filename + '/' + filename + 'Pos.jpg'))  
    # fig_p.clf()
    plt.close(fig_p)
    

    fig_v.savefig(os.path.join('./simulation_result/' + filename + '/' + filename + 'Vel.svg'))
    fig_v.savefig(os.path.join('./simulation_result/' + filename + '/' + filename + 'Vel.jpg'))  
    # fig_v.clf()
    plt.close(fig_v)

    fig_a.savefig(os.path.join('./simulation_result/' + filename + '/' + filename + 'Acc.svg'))
    fig_a.savefig(os.path.join('./simulation_result/' + filename + '/' + filename + 'Acc.jpg'))  
    # fig_a.clf()
    plt.close(fig_a)



# 畫 路徑圖

# =========================================================
# Polymorphic dispatch helpers (replace long if/elif chains)
# =========================================================

_METHOD_STYLE = {
    # method_name: (dash_pattern, color)
    "Method 1": ((1, 1), "blue"),
    "Method 2": ((2, 1), "g"),
    "Method 3": ((2, 2), "r"),
    "Method 4": ((3, 1), "orange"),
}

def _clamp_index(i: int, n: int) -> int:
    if n <= 0:
        return 0
    return max(0, min(int(i), n - 1))

def _as_vec3(x):
    arr = np.asarray(x, dtype=float).reshape(-1)
    if arr.size < 3:
        raise ValueError(f"Expected 3D vector, got shape {np.asarray(x).shape}")
    return [float(arr[0]), float(arr[1]), float(arr[2])]

def _get_series_vec3(obj, attr: str, idx: int, fallback_attr: str = None):
    """Return 3D vector from obj.<attr>[idx] if present; otherwise fallback to obj.<fallback_attr>."""
    if hasattr(obj, attr):
        series = getattr(obj, attr)
        if series is not None and len(series) > 0:
            j = _clamp_index(idx, len(series))
            return _as_vec3(series[j])
    if fallback_attr is not None and hasattr(obj, fallback_attr):
        return _as_vec3(getattr(obj, fallback_attr))
    return None

# ----- Robot drawers -----
def _draw_robot_capsule(ax, robot, idx: int):
    center = _get_series_vec3(robot, "centers", idx, fallback_attr="center")
    bx = _get_series_vec3(robot, "orientations", idx, fallback_attr="bx")
    if center is None or bx is None:
        return
    draw_Capsule(ax, center, robot.radius, robot.length, bx, ratio=1, color="blue", alpha=0.05)

def _draw_robot_semi_capsule(ax, robot, idx: int):
    center = _get_series_vec3(robot, "centers1", idx, fallback_attr="center")
    bx = _get_series_vec3(robot, "orientations1", idx, fallback_attr="bx")
    if center is None or bx is None:
        return
    draw_Semi_Capsule(ax, center, robot.radius, robot.length, bx, ratio=1, color="blue", alpha=0.05)

def _draw_robot_cylinder(ax, robot, idx: int):
    center = _get_series_vec3(robot, "centers2", idx, fallback_attr="center")
    bx = _get_series_vec3(robot, "orientations2", idx, fallback_attr="bx")
    if center is None or bx is None:
        return
    draw_Cylinder(ax, center, robot.radius, robot.length, bx, ratio=1, color="blue", alpha=0.05)

def _draw_robot_cup(ax, robot, idx: int):
    center = _get_series_vec3(robot, "centers2", idx, fallback_attr="center")
    bx = _get_series_vec3(robot, "orientations2", idx, fallback_attr="bx")
    if center is None or bx is None:
        return
    draw_Cup(ax, center, robot.length, robot.radius_min, robot.radius_max, bx, ratio=1, color="blue", alpha=0.05)

_ROBOT_DRAWERS = {
    "Capsule": _draw_robot_capsule,
    "Semi_Capsule": _draw_robot_semi_capsule,
    "Bowl": _draw_robot_semi_capsule,     # bowl-robot was rendered as semi-capsule in the original code
    "Cylinder": _draw_robot_cylinder,
    "Cup": _draw_robot_cup,
}

# ----- Obstacle drawers -----
def _draw_obstacle_bowl(ax, ob):
    center = _as_vec3(ob.center)
    draw_Ellipsoid(ax, center, ob.U, ob.Q, ratio=1, color="black", alpha=0.1, hemisphere="bottom")
    draw_Ellipsoid(ax, center, ob.U, ob.Q, ratio=ob.safe_dis, color="r", alpha=0.03, hemisphere="bottom")

def _draw_obstacle_capsule(ax, ob):
    center = _as_vec3(ob.center)
    bx = _as_vec3(ob.bx)
    draw_Capsule(ax, center, ob.radius, ob.length, bx, ratio=1, color="black", alpha=0.1)
    draw_Capsule(ax, center, ob.radius, ob.length, bx, ratio=ob.safe_dis, color="r", alpha=0.03)

def _draw_obstacle_cylinder(ax, ob):
    center = _as_vec3(ob.center)
    bx = _as_vec3(ob.bx)
    draw_Cylinder(ax, center, ob.radius, ob.length, bx, ratio=1, color="black", alpha=0.1)
    draw_Cylinder(ax, center, ob.radius, ob.length, bx, ratio=ob.safe_dis, color="r", alpha=0.03)

def _draw_obstacle_cup(ax, ob):
    center = _as_vec3(ob.center)
    bx = _as_vec3(ob.bx)
    draw_Cup(ax, center, ob.length, ob.radius_min, ob.radius_max, bx, ratio=1, color="black", alpha=0.1)
    draw_Cup(ax, center, ob.length, ob.radius_min, ob.radius_max, bx, ratio=ob.safe_dis, color="r", alpha=0.03)

_OBSTACLE_DRAWERS = {
    "Bowl": _draw_obstacle_bowl,
    "Capsule": _draw_obstacle_capsule,
    "Cylinder": _draw_obstacle_cylinder,
    "Cup": _draw_obstacle_cup,
}

def _style_for_method(method_name: str):
    dash, color = _METHOD_STYLE.get(method_name, ((1, 1), "blue"))
    return dash, color


# =========================================================
# Draw path (polymorphic version)
# =========================================================
def draw_all_path_modified(records, fig_idx=1, proportion=100, filename=''):
    fig_path = plt.figure(fig_idx)
    plt.tight_layout()
    ax = fig_path.add_subplot(111, projection='3d')

    for i, record in enumerate(records):
        dashes, color = _style_for_method(getattr(record, "method", ""))

        # demo / start / goal only once
        if i == 0 and record.y_demo is not None and record.y_reproduce is not None:
            ax.plot(record.y_demo[:, 0], record.y_demo[:, 1], record.y_demo[:, 2],
                    color='b', label='demo', alpha=0.2)
            ax.plot(record.y_reproduce[0, 0], record.y_reproduce[0, 1], record.y_reproduce[0, 2],
                    color='r', label='start', marker='o', markersize=20)
            ax.plot(record.y_demo[-1, 0], record.y_demo[-1, 1], record.y_demo[-1, 2],
                    color='g', label='goal', marker='*', markersize=20)

        if record.y_reproduce is None:
            continue

        draw_idx = int(record.y_reproduce.shape[0] * proportion / 100)
        draw_idx = max(1, min(draw_idx, record.y_reproduce.shape[0]))

        ax.plot(record.y_reproduce[:draw_idx, 0], record.y_reproduce[:draw_idx, 1], record.y_reproduce[:draw_idx, 2],
                linestyle='--', label=getattr(record, "method", f"Method {i+1}"),
                dashes=dashes, color=color)

    # Use the last record as reference for envelope drawing (same as original behavior)
    if len(records) > 0:
        record0 = records[0]
        # pick an index for robot envelopes: follow the drawn trajectory index if possible
        idx_for_env = 0
        if getattr(record0, "y_reproduce", None) is not None:
            idx_for_env = record0.y_reproduce.shape[0] - 1
        # Robot envelopes
        for robot in getattr(record0, "robot_envelopes", []) or []:
            drawer = _ROBOT_DRAWERS.get(getattr(robot, "type", ""), None)
            if drawer:
                drawer(ax, robot, idx_for_env)

        # Obstacle envelopes
        for ob in getattr(record0, "obstacle_envelopes", []) or []:
            drawer = _OBSTACLE_DRAWERS.get(getattr(ob, "type", ""), None)
            if drawer:
                drawer(ax, ob)

    bbox_to_anchor = (-0.05, 1.05) if len(records) > 2 else (-0.05, 1.0)
    ax.legend(fontsize=25, loc='upper left', bbox_to_anchor=bbox_to_anchor)
    ax.set_xlabel('X (m)', fontsize=25, labelpad=20)
    ax.set_ylabel('Y (m)', fontsize=25, labelpad=20)
    ax.set_zlabel('Z (m)', fontsize=25, labelpad=20)
    ax.tick_params(axis='both', which='major', labelsize=25)
    ax.view_init(elev=0, azim=-180)
    ax.axis('equal')
    fig_path.set_size_inches(1920 / fig_path.dpi, 1080 / fig_path.dpi)

    directory = './simulation_result/' + filename + '/'
    os.makedirs(directory, exist_ok=True)

    fig_path.savefig(os.path.join(directory, filename + str(proportion) + '.svg'))
    fig_path.savefig(os.path.join(directory, filename + str(proportion) + '.jpg'))
    plt.close(fig_path)


# =========================================================
# Draw path animation (polymorphic version)
# =========================================================
def draw_all_path_anime_modified(records, filename=''):
    fig_path = plt.figure(12)
    plt.tight_layout()
    ax = fig_path.add_subplot(111, projection='3d')

    maxframe = 0
    for record in records:
        if getattr(record, "y_reproduce", None) is not None:
            maxframe = max(maxframe, record.y_reproduce.shape[0])

    dash_list = [(1, 1), (2, 1), (2, 2), (3, 1)]
    colors = ['blue', 'g', 'r', 'orange']

    def update(frame):
        ax.cla()

        for i, record in enumerate(records):
            if record.y_reproduce is None:
                continue
            max_frame = min(frame, record.y_reproduce.shape[0])

            ax.plot(record.y_reproduce[:max_frame, 0],
                    record.y_reproduce[:max_frame, 1],
                    record.y_reproduce[:max_frame, 2],
                    linestyle='--',
                    label=getattr(record, "method", f"Method {i+1}"),
                    dashes=dash_list[i % len(dash_list)],
                    color=colors[i % len(colors)])

            # Only draw envelopes from the first record to avoid duplicates
            if i == 0:
                # Robots (time-varying)
                for robot in getattr(record, "robot_envelopes", []) or []:
                    drawer = _ROBOT_DRAWERS.get(getattr(robot, "type", ""), None)
                    if drawer:
                        drawer(ax, robot, max_frame - 1)

                # Obstacles (static)
                for ob in getattr(record, "obstacle_envelopes", []) or []:
                    drawer = _OBSTACLE_DRAWERS.get(getattr(ob, "type", ""), None)
                    if drawer:
                        drawer(ax, ob)

        # Demo / start / goal (use first record)
        if len(records) > 0:
            record0 = records[0]
            if record0.y_demo is not None and record0.y_reproduce is not None:
                max_demo = min(frame, record0.y_demo.shape[0])
                ax.plot(record0.y_demo[:max_demo, 0], record0.y_demo[:max_demo, 1], record0.y_demo[:max_demo, 2],
                        color='b', label='demo', alpha=0.2)
                ax.plot(record0.y_reproduce[0, 0], record0.y_reproduce[0, 1], record0.y_reproduce[0, 2],
                        color='r', label='start', marker='o', markersize=20)
                ax.plot(record0.y_demo[-1, 0], record0.y_demo[-1, 1], record0.y_demo[-1, 2],
                        color='g', label='goal', marker='*', markersize=20)

        ax.view_init(elev=0, azim=-180)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_aspect('equal')
        ax.set_xlim([ 0.2, 0.7]) 
        ax.set_ylim([-0.4, 0.4])  
        ax.set_zlim([-0.1, 0.3])
        ax.axis('equal')

    # ani = FuncAnimation(fig_path, update, frames=maxframe, interval=50)
    directory = './simulation_result/' + filename + '/'
    os.makedirs(directory, exist_ok=True)
    with tqdm(total=len(range(0, maxframe, 10)), desc="Rendering Animation") as pbar:
        def update_with_progress(frame):
            pbar.update(1)
            return update(frame)

        ani = FuncAnimation(fig_path, update_with_progress, frames=range(0, maxframe, 10), interval=10, blit=False)
        ani.save(os.path.join('./simulation_result/' + filename + '/' + filename + '.gif'), writer='pillow', fps=30, dpi=150)
    plt.close(fig_path)

def draw_all_error_modified(records, line_start, line_end, filename=''):
    fig_contour = plt.figure(100)
    dash = [(1, 1), (2, 1), (2, 2), (3, 1)]
    colors = ['blue', 'g', 'r', 'orange']
    for i, record in enumerate(records):
        contour_error = []
        tt = np.linspace(0, 0.008*record.y_reproduce.shape[0], record.y_reproduce.shape[0])
        for j in range(record.y_reproduce.shape[0]):
            contour_error.append(1000*min_distance_to_line(record.y_reproduce[j], line_start, line_end))
        plt.plot(tt, contour_error, label=record.method, dashes=dash[i], color=colors[i])
    
    directory = './simulation_result/' + filename + '/'
    os.makedirs(directory, exist_ok=True)

    plt.title("Contour Error",fontsize=20)
    plt.xlabel('Time (s)',fontsize=20, labelpad=20)
    plt.ylabel('Error (mm)',fontsize=20, labelpad=20)
    plt.legend(fontsize=15)
    plt.tick_params(axis='both', which='major', labelsize=20)
    fig_contour.set_size_inches(1920/fig_contour.dpi, 1080/fig_contour.dpi)
    plt.savefig(os.path.join('./simulation_result/' + filename + '/' + filename + 'Contour_Error.svg'))
    plt.savefig(os.path.join('./simulation_result/' + filename + '/' + filename + 'Contour_Error.jpg'))
    # plt.clf()
    plt.close(fig_contour)

    fig_dcbf = plt.figure(102)
    for i, record in enumerate(records):
        dBs = np.array(record.dBs)
        tt = np.linspace(0, 0.008*record.y_reproduce.shape[0], record.y_reproduce.shape[0]-1)
        plt.plot(tt, dBs[:, 0], label='dcbf1')
        plt.plot(tt, dBs[:, 1], label='dcbf2')
        plt.plot(tt, dBs[:, 2], label='dcbf3')
        plt.plot(tt, dBs[:, 3], label='dcbf4')
        plt.plot(tt, dBs[:, 4], label='dcbf5')
        plt.plot(tt, dBs[:, 5], label='dcbf6')
    
    directory = './simulation_result/' + filename + '/'
    os.makedirs(directory, exist_ok=True)

    plt.title("CBF value", fontsize=20)
    plt.xlabel('Time (s)', fontsize=20, labelpad=20)
    plt.ylim(-10.0, 10.0)
    plt.legend(fontsize=15)
    plt.tick_params(axis='both', which='major', labelsize=20)
    fig_dcbf.set_size_inches(1920/fig_dcbf.dpi, 1080/fig_dcbf.dpi)
    plt.savefig(os.path.join('./simulation_result/' + filename + '/' + filename + 'dCBF.svg'))
    plt.savefig(os.path.join('./simulation_result/' + filename + '/' + filename + 'dCBF.jpg'))
    # plt.clf()
    plt.close(fig_dcbf)


def draw_cbf_modified(records, filename=''):
    fig_cbf = plt.figure(101)
    for i, record in enumerate(records):
        tt = np.linspace(0, 0.008*record.y_reproduce.shape[0], record.y_reproduce.shape[0]-1)
        plt.plot(tt, np.array(record.Bs).squeeze(axis=2), label=record.method)
    
    
    plt.axhline(y=0, color='r', linestyle='-')
    
    directory = './simulation_result/' + filename + '/'
    os.makedirs(directory, exist_ok=True)

    plt.title("CBF value", fontsize=20)
    plt.xlabel('Time (s)', fontsize=20, labelpad=20)
    plt.legend(fontsize=15)
    plt.tick_params(axis='both', which='major', labelsize=20)
    fig_cbf.set_size_inches(1920/fig_cbf.dpi, 1080/fig_cbf.dpi)
    plt.savefig(os.path.join('./simulation_result/' + filename + '/' + filename + 'CBF.svg'))
    plt.savefig(os.path.join('./simulation_result/' + filename + '/' + filename + 'CBF.jpg'))
    # plt.clf()
    plt.close(fig_cbf)

def check_in_obstacle(record):
    for i in range(record.y_reproduce.shape[0]):
        flag = (record.y_reproduce[i, 0]-record.ob_centers[i, 0])**2/record.ob.radius_x**2 \
              +(record.y_reproduce[i, 1]-record.ob_centers[i, 1])**2/record.ob.radius_y**2 \
              +(record.y_reproduce[i, 2]-record.ob_centers[i, 2])**2/record.ob.radius_z**2 - 1 < 0
        if flag:
            # print(record.method, record.y_reproduce[i, :])
            # os.system('pause')
            return True
    return False

def write_and_print(s, filename='output'):
    directory = './simulation_result/' + filename + '/'
    os.makedirs(directory, exist_ok=True)

    filename_new = './simulation_result/'+ filename + '/' + filename + '.txt'
    with open(filename_new, 'a') as f:
        print(s)
        f.write(s + '\n')

    # filename_new = './simulation_result/' + filename + '.txt'
    # with open(filename_new, 'a') as f:
    #     f.write(s + '\n')
    