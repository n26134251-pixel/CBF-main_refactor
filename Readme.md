# 程式結構
- simulation_result
- utils
    - DMP
      - func_txt_file
      - Canonical_System.py
    - DMP.py
  - Control_Affine_System.py
  - data_visualizing.py
  - gen_Trajectory.py
  - SDF.py
- main.py

## main.py
1. obstacle_setting()：障礙物設置
2. robot_setting()：機械手臂包裹體設置
3. dmp_cbf()：取得模擬紀錄
4. sim(filename)：呼叫紀錄程式

## func_txt_file
1. f.txt  
系統 f 項
2. g.txt  
系統 g 項

## Control_Affine_System.py
1. create_constraints()  
提供 CBF constraints 設置  
**當狀態維度有變時需更改**

## DMP.py
1. reproduce()
2. step()  
該如何更新  
a. 僅 位置(DMP) 需加入修改量 (Coupling Term)  
b. 僅 方向(ADC) 需加入修改量 (Virtual Force)  
c. 位置(DMP)與方向(ADC)皆考慮修該量 (Coupling Term + Virtual Force)  
問題：可否不管上述哪個方案，均維持相同寫法 ?

## SDF.py
1. SDF()  寫法
2. dSDF() 寫法

## data_visualizing.py
圖像顯示須包含方向



"# CBF" 
