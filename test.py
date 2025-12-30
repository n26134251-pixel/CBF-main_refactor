import unittest
import numpy as np
from unittest.mock import MagicMock, patch, ANY
from casadi import SX

# 1. 引入您原本的模組 (針對目前的 Legacy Code)
from main import obstacle_setting, robot_setting
from utils.SDF import SDF_CBF
from utils.gen_Trajectory import sCurve_Params, gen_Scurve
from utils.data_visualizing import draw_all_path_modified, draw_all_path_anime_modified

class TestCBFBaseline(unittest.TestCase):
    """
    【重構前的基準線測試】
    這份測試完全針對目前的程式碼撰寫。
    它的目的是建立「保護網」，確保重構過程不會改變程式的行為。
    """

    # =========================================================================
    # 針對重構重點 1: Long Method & Duplicated Code (main.py -> obstacle_setting)
    # 目前狀況：obstacle_setting 裡面寫了很長的屬性設定，還有重複代碼。
    # 測試策略：我們不管裡面寫得多亂，只驗證「產出的結果」是不是對的。
    # =========================================================================
    def test_obstacle_setting_existence(self):
        """
        [彈性驗證] 
        不再檢查 len(obstacles) == 3。
        而是檢查：我們在意的那些「核心障礙物」是否都有被正確設定？
        這樣以後您新增第 4、第 5 個障礙物，這個測試依然會通過 (Green)。
        """
        obstacles = obstacle_setting()
        
        # 定義我們預期「必須存在」的障礙物特徵 (Type + Center)
        expected_obstacles = [
            {"type": "Bowl",     "center": np.array([0.35, 0.0, 0.063])},
            {"type": "Cylinder", "center": np.array([0.55, 0.0, 0.04])},
            {"type": "Cup",      "center": np.array([0.5, -0.15, 0.088])}
        ]

        # 檢查每一個預期的障礙物，是否能在實際列表中找到
        for expected in expected_obstacles:
            found = False
            for real_ob in obstacles:
                # 比對型別與中心點 (容許些微誤差)
                if (real_ob.type == expected["type"] and 
                    np.allclose(real_ob.center, expected["center"], atol=1e-5)):
                    found = True
                    break
            
            self.assertTrue(found, f"核心障礙物遺失！找不到 Type={expected['type']} 且 Center={expected['center']} 的物件。")

        print(f"✅ [Pass] 障礙物設定測試通過 (目前共 {len(obstacles)} 個障礙物，核心物件皆存在)")

    # =========================================================================
    # Part 2: 多種形狀的邏輯測試 (針對 SDF.py 的 Simulated Polymorphism)
    # 
    # 這裡針對每一種形狀 (Bowl, Cylinder, Cup, Semi_Capsule) 
    # 驗證 SDF 是否能產生正確數量的限制條件 (Constraints)。
    # =========================================================================
    
    def _create_mock_shape(self, shape_type):
        """輔助函式：快速建立假物件，避免重複代碼"""
        mock_obj = MagicMock()
        mock_obj.type = shape_type
        # 給予一些通用預設值，避免 crash
        mock_obj.center = np.array([0,0,0])
        mock_obj.bx = np.array([0,0,1])
        mock_obj.radius = 0.1
        mock_obj.radius_max = 0.2
        mock_obj.radius_min = 0.1
        mock_obj.length = 0.5
        mock_obj.safe_dis = 1.0
        mock_obj.U = np.eye(3) # Bowl 需要
        mock_obj.Q = np.eye(3) # Bowl 需要
        mock_obj.ini_Rot = np.eye(3) # Robot 需要
        mock_obj.center_bias = np.array([0,0,0]) # Robot 需要
        mock_obj.obs = 1
        mock_obj.orientations = [] 
        mock_obj.centers = []
        mock_obj.ori = [0,0,0] # Robot 需要
        # 繪圖需要的軌跡資料
        mock_obj.y_reproduce = np.zeros((10, 3))  # 10 個時間步，每個 3D 座標
        mock_obj.bx_reproduce = np.tile(np.array([0, 0, 1]), (10, 1))  # 10 個時間步，每個方向向量
        return mock_obj

    def test_sdf_logic_capsule(self):
        """測試 Capsule 形狀邏輯 (預期產生 3 個限制: g1, g2, g3)"""
        sdf = SDF_CBF()
        robot = self._create_mock_shape("Capsule")
        obs = self._create_mock_shape("Capsule") # 假設障礙物也是 Capsule
        
        sdf.create_constraint(robot, obs)
        
        # 驗證 robot_g 維度
        self.assertIsNotNone(sdf.robot_g)
        self.assertEqual(sdf.robot_g.shape[0], 3, "Capsule Robot 應產生 3 個限制條件")
        # 驗證 obstacle_g 維度 (Capsule Obstacle 也是 3 個)
        self.assertEqual(sdf.obstacle_g.shape[0], 3, "Capsule Obstacle 應產生 3 個限制條件")
        print("✅ [Pass] Capsule 形狀邏輯測試通過")

    def test_sdf_logic_cylinder(self):
        """測試 Cylinder 形狀邏輯 (SDF中定義 Cylinder 有 5 個限制)"""
        sdf = SDF_CBF()
        robot = self._create_mock_shape("Cylinder")
        obs = self._create_mock_shape("Cylinder")
        
        sdf.create_constraint(robot, obs)
        
        # 根據 SDF.py 原始碼: Cylinder robot 有 g1~g5
        self.assertEqual(sdf.robot_g.shape[0], 5, "Cylinder Robot 應產生 5 個限制條件")
        # Obstacle Cylinder 也有 g1~g5
        self.assertEqual(sdf.obstacle_g.shape[0], 5, "Cylinder Obstacle 應產生 5 個限制條件")
        print("✅ [Pass] Cylinder 形狀邏輯測試通過")

    def test_sdf_logic_bowl(self):
        """測試 Bowl 形狀邏輯"""
        sdf = SDF_CBF()
        # 根據 SDF.py，Robot 若是 Bowl 會走 Semi_Capsule 的邏輯 (g1~g4)
        robot = self._create_mock_shape("Bowl") 
        # Obstacle 若是 Bowl 會有獨特邏輯 (g1, g2)
        obs = self._create_mock_shape("Bowl")
        
        sdf.create_constraint(robot, obs)
        
        # Robot (Bowl/Semi_Capsule logic) -> 4 constraints
        self.assertEqual(sdf.robot_g.shape[0], 4, "Bowl Robot (視為 Semi_Capsule) 應產生 4 個限制條件")
        # Obstacle (Bowl logic) -> 2 constraints
        self.assertEqual(sdf.obstacle_g.shape[0], 2, "Bowl Obstacle 應產生 2 個限制條件")
        print("✅ [Pass] Bowl 形狀邏輯測試通過")

    def test_sdf_logic_cup(self):
        """測試 Cup 形狀邏輯"""
        sdf = SDF_CBF()
        # 根據 SDF.py，Robot 若是 Cup 會走 Cylinder 的邏輯 (g1~g5)
        robot = self._create_mock_shape("Cup")
        # Obstacle 若是 Cup 會有獨特邏輯 (g1~g5)
        obs = self._create_mock_shape("Cup")
        
        sdf.create_constraint(robot, obs)
        
        # Robot (Cup/Cylinder logic) -> 5 constraints
        self.assertEqual(sdf.robot_g.shape[0], 5, "Cup Robot (視為 Cylinder) 應產生 5 個限制條件")
        # Obstacle (Cup logic) -> 5 constraints
        self.assertEqual(sdf.obstacle_g.shape[0], 5, "Cup Obstacle 應產生 5 個限制條件")
        print("✅ [Pass] Cup 形狀邏輯測試通過")

    def test_sdf_logic_semi_capsule(self):
        """測試 Semi_Capsule 形狀邏輯"""
        sdf = SDF_CBF()
        robot = self._create_mock_shape("Semi_Capsule")
        obs = self._create_mock_shape("Capsule") # 隨意配一個障礙物
        
        sdf.create_constraint(robot, obs)
        
        # Robot (Semi_Capsule logic) -> 4 constraints
        self.assertEqual(sdf.robot_g.shape[0], 4, "Semi_Capsule Robot 應產生 4 個限制條件")
        print("✅ [Pass] Semi_Capsule 形狀邏輯測試通過")


    # =========================================================================
    # 針對重構重點 3: Primitive Obsession (gen_Trajectory.py -> gen_Scurve)
    # 目前狀況：函式接收一個巨大的字典，難以維護。
    # 測試策略：鎖定輸入字典與輸出軌跡的關係。
    # =========================================================================
    def test_trajectory_generation(self):
        """
        [驗證] gen_Scurve 目前的計算邏輯是否正確。
        重構後：當您將參數封裝成物件 (Parameter Object) 時，計算結果應該要一模一樣。
        """
        # Arrange: 準備原始的字典參數
        raw_params = {
            'Pini': np.array([0.0, 0.0, 0.0]),
            'Pend': np.array([1.0, 1.0, 1.0]),
            'Amax': np.array([1.0, 1.0, 1.0]),
            'aavg': np.array([0.5, 0.5, 0.5]),
            'Vmax': np.array([0.5, 0.5, 0.5]),
            'sampT': 0.1,
            'eff': np.array([0, 0, 0])
        }
        # 使用現有的包裝類別
        c_param = sCurve_Params(raw_params)

        # Act
        trajectory = gen_Scurve(c_param)

        # Assert
        self.assertTrue(len(trajectory) > 0)
        cmd = trajectory[0]
        # 驗證起點與終點是否正確 (這是 S-Curve 最基本的要求)
        np.testing.assert_array_almost_equal(cmd.P[0], raw_params['Pini'])
        # S-Curve 最後一點應接近目標點
        np.testing.assert_array_almost_equal(cmd.P[-1], raw_params['Pend'], decimal=1)

        print("✅ [Pass] 軌跡生成基準測試通過 (Primitive Obsession 重構保護網已建立)")

    # =========================================================================
    # Part 4: 繪圖邏輯測試 (針對 Visualization Refactoring)
    # 使用 Mock 技術隔離 matplotlib，驗證繪圖指令是否正確發出
    # =========================================================================
    @patch('matplotlib.pyplot.figure') # Mock 掉圖表視窗
    def test_visualization_polymorphism(self, mock_figure):
        """
        [驗證] draw_all_path_modified 是否正確呼叫了對應形狀的繪圖指令。
        重構後：我們期望看到針對不同形狀，程式會去呼叫對應的 draw 方法。
        """
        # 1. Arrange: 準備假資料 (Record)
        mock_record = MagicMock()
        mock_record.method = 'Test_Method'
        mock_record.y_demo = np.zeros((10, 3))
        mock_record.y_reproduce = np.zeros((10, 3))
        
        # 加入不同類型的機器人，測試多型繪圖是否生效
        # 這裡模擬重構後的物件，每個 robot 應該要有自己的 draw 呼叫行為
        robot_capsule = self._create_mock_shape("Capsule")
        robot_cylinder = self._create_mock_shape("Cylinder")
        mock_record.robot_envelopes = [robot_capsule, robot_cylinder]
        mock_record.obstacle_envelopes = []

        # 模擬 Axes 物件
        mock_ax = MagicMock()
        mock_figure.return_value.add_subplot.return_value = mock_ax

        # 2. Act: 執行繪圖函式 (只測試靜態繪圖，跳過動畫以避免 Mock 複雜度)
        draw_all_path_modified([mock_record], fig_idx=1, proportion=100)

        # 3. Assert: 驗證繪圖行為
        # 檢查是否呼叫了 plot_wireframe (這是畫 Capsule/Cylinder 的核心指令)
        # 如果重構正確，無論是 Capsule 還是 Cylinder，最終都應該呼叫底層的繪圖 API
        self.assertTrue(mock_ax.plot_wireframe.called, "應該要呼叫 plot_wireframe 來繪製 3D 物件")
        
        # 進階驗證：Capsule 和 Cylinder 應該會貢獻多次 draw calls
        # 根據原始碼，Capsule 畫 3 次 (上/中/下)，Cylinder 畫 3 次
        # 所以總共至少應該呼叫 6 次 plot_wireframe
        self.assertGreaterEqual(mock_ax.plot_wireframe.call_count, 6)

        print("✅ [Pass] 繪圖邏輯測試通過 (Mock 驗證成功)")

if __name__ == '__main__':
    unittest.main()