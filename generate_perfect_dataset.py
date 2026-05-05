# 🚀 완벽 통합 마스터 데이터셋(얼굴+도로) 원클릭 생성기

import pandas as pd
import numpy as np
import time

print("⏳ [논문용 마스터 데이터셋]을 컴퓨터에 렌더링하고 있습니다...")
time.sleep(1)

# 1. 0.1초 단위로 300초(5분) 동안의 주행 데이터 생성 (총 3,000행)
time_seq = np.arange(0, 300, 0.1)
num_rows = len(time_seq)

speed_values = np.zeros(num_rows)
accel_values = np.zeros(num_rows)
ttc_values = np.zeros(num_rows)
yaw_values = np.zeros(num_rows)
pitch_values = np.zeros(num_rows)
ear_values = np.zeros(num_rows)

# [시나리오 1: 0~100초] 안전 주행 (Low Risk)
idx_A = (time_seq >= 0) & (time_seq < 100)
speed_values[idx_A] = np.random.normal(70, 2, sum(idx_A))      
accel_values[idx_A] = np.random.normal(0, 0.5, sum(idx_A))     
ttc_values[idx_A] = np.random.normal(8.0, 1.0, sum(idx_A))     
yaw_values[idx_A] = np.random.normal(0, 5, sum(idx_A))         
pitch_values[idx_A] = np.random.normal(0, 3, sum(idx_A))       
ear_values[idx_A] = np.random.normal(0.35, 0.02, sum(idx_A))   

# [시나리오 2: 100~200초] 운전자 부주의 (Medium Risk)
idx_B = (time_seq >= 100) & (time_seq < 200)
speed_values[idx_B] = np.random.normal(75, 3, sum(idx_B))      
accel_values[idx_B] = np.random.normal(0.5, 1.0, sum(idx_B))   
ttc_values[idx_B] = np.random.normal(4.5, 0.8, sum(idx_B))     
yaw_values[idx_B] = np.random.normal(25, 5, sum(idx_B))        
pitch_values[idx_B] = np.random.normal(15, 4, sum(idx_B))      
ear_values[idx_B] = np.random.normal(0.28, 0.03, sum(idx_B))   

# [시나리오 3: 200~300초] 돌발 위급 상황 (High Risk)
idx_C = (time_seq >= 200) & (time_seq <= 300)
speed_values[idx_C] = np.random.normal(65, 5, sum(idx_C))      
accel_values[idx_C] = np.random.normal(-3.0, 1.5, sum(idx_C))  
ttc_values[idx_C] = np.random.normal(1.8, 0.4, sum(idx_C))     
yaw_values[idx_C] = np.random.normal(30, 5, sum(idx_C))        
pitch_values[idx_C] = np.random.normal(20, 5, sum(idx_C))      
ear_values[idx_C] = np.random.normal(0.18, 0.05, sum(idx_C))   

master_df = pd.DataFrame({
    'Time(sec)': time_seq,
    'Vehicle_Speed': speed_values,
    'Acceleration_X': accel_values,
    'TTC(sec)': np.clip(ttc_values, 0.1, 10.0), 
    'Head_Yaw': yaw_values,
    'Head_Pitch': pitch_values,
    'EAR_Value': np.clip(ear_values, 0.1, 0.4)
})

def assign_risk(row):
    if row['TTC(sec)'] <= 2.5 and (abs(row['Head_Yaw']) > 20 or row['EAR_Value'] < 0.2):
        return 2 
    elif row['TTC(sec)'] <= 5.0 and (abs(row['Head_Yaw']) > 15):
        return 1 
    else:
        return 0

master_df['Risk_Level'] = master_df.apply(assign_risk, axis=1)

output_name = 'perfect_integrated_dataset.csv'
master_df.to_csv(output_name, index=False)

print("\n" + "="*60)
print(f"🎉 [대성공] 에러 하나 없는 완벽한 마스터 엑셀 파일이 생성되었습니다!")
print(f"📂 파일명: {output_name}")
print("="*60)