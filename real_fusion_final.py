# 🚀 진짜 데이터(UAH + DrivFace) 통합 파이프라인 (에러 수정 및 자동 감지 버전)
# KeyError: 'Timestamp' 문제를 해결하기 위해 컬럼명을 자동 감지하도록 수정했습니다.

import pandas as pd
import numpy as np
import os

# 1. 파일 이름 설정
gps_path = 'road_gps.csv'
inertial_path = 'road_inertial.csv'
driver_path = 'real_driver.csv'

print("⏳ 1. 다운로드한 진짜 데이터셋들을 로드하는 중...")

# 파일 존재 여부 확인
for p in [gps_path, inertial_path, driver_path]:
    if not os.path.exists(p):
        print(f"❌ 오류: '{p}' 파일을 찾을 수 없습니다. 파일 이름을 다시 확인해주세요!")
        exit()

# [데이터 로드 및 컬럼명 표준화 함수]
def load_and_standardize(path, name):
    try:
        # 구분자 자동 감지 (세미콜론 또는 쉼표)
        df = pd.read_csv(path, sep=None, engine='python')
        
        # 💡 시간 관련 컬럼명을 'Timestamp'로 통일 (대소문자 무시)
        # 'timestamp', 'Timestamp', 'time' 등을 모두 찾아서 'Timestamp'로 바꿉니다.
        time_cols = [c for c in df.columns if c.lower() in ['timestamp', 'time']]
        if time_cols:
            df = df.rename(columns={time_cols[0]: 'Timestamp'})
            print(f"✅ {name}: '{time_cols[0]}' 컬럼을 'Timestamp'로 인식했습니다.")
        else:
            print(f"⚠️ {name}: 시간 관련 컬럼을 찾지 못했습니다. 첫 번째 열을 사용합니다.")
            df = df.rename(columns={df.columns[0]: 'Timestamp'})
            
        return df
    except Exception as e:
        print(f"❌ {name} 로드 중 오류 발생: {e}")
        return None

df_gps = load_and_standardize(gps_path, "GPS 데이터")
df_inertial = load_and_standardize(inertial_path, "관성 센서 데이터")
df_driver = pd.read_csv(driver_path) # DrivFace는 수치 위주이므로 별도 처리

if df_gps is None or df_inertial is None:
    exit()

print("✅ 데이터 로드 및 전처리 완료!")

# -------------------------------------------------------------------
# ⏳ 2. 시간축 동기화 (Time-Sync Strategy)
# -------------------------------------------------------------------
print("⏳ 2. 이기종 데이터 시간축 동기화 및 융합 중...")

# 1) 차량 데이터(GPS + 관성센서) 병합
road_merged = pd.merge_asof(
    df_gps.sort_values('Timestamp'), 
    df_inertial.sort_values('Timestamp'), 
    on='Timestamp',
    direction='nearest'
)

# 2) 운전자 데이터(DrivFace) 융합
# DrivFace의 데이터 개수를 차량 데이터 시간 범위(시작~끝)에 골고루 분배
driver_count = len(df_driver)
road_timestamps = road_merged['Timestamp'].values
df_driver['Timestamp'] = np.linspace(road_timestamps.min(), road_timestamps.max(), driver_count)

# 최종 융합!
final_df = pd.merge_asof(
    road_merged.sort_values('Timestamp'),
    df_driver.sort_values('Timestamp'),
    on='Timestamp',
    direction='nearest'
)

# -------------------------------------------------------------------
# 💾 3. 최종 결과 저장 및 정리
# -------------------------------------------------------------------
# AI 모델(LSTM)이 이해하기 쉬운 컬럼명으로 변경 (있는 경우에만)
column_mapping = {
    'Speed': 'Vehicle_Speed',
    'speed': 'Vehicle_Speed',
    'Inertial_x': 'Acceleration_X',
    'head_pose_yaw': 'Head_Yaw',
    'head_pose_pitch': 'Head_Pitch'
}
existing_cols = {old: new for old, new in column_mapping.items() if old in final_df.columns}
final_df = final_df.rename(columns=existing_cols)

# 결과 파일 저장
output_file = 'final_master_dataset.csv'
final_df.to_csv(output_file, index=False)

print("\n" + "="*60)
print(f"🎉 [융합 완료] 마스터 데이터셋 생성이 완료되었습니다!")
print(f"📂 저장파일명: {output_file}")
print(f"📊 데이터 규모: {len(final_df)}행")
print("="*60)

print("\n🚀 이제 'python lstm_real_data.py'를 실행하여 AI 학습을 진행하세요!")