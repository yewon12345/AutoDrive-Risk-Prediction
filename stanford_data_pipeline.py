# 🚀 정형 데이터(숫자) 직접 활용 파이프라인
# 무거운 영상 처리(비전 AI)를 건너뛰고, 스탠포드 연구진이 미리 추출해둔 '숫자'만 가져와서 바로 병합합니다.

import pandas as pd
import numpy as np
import os

print("⏳ 1. 스탠포드 정형 데이터(숫자)를 직접 불러옵니다...")

# -------------------------------------------------------------------
# [1] 스탠포드 정형 데이터 로드 (가정)
# 실제 깃허브(new_params 폴더)에서 다운받은 txt/csv 파일을 읽어옵니다.
# 여기서는 다운받은 파일이 'stanford_params.csv'라고 가정합니다.
# -------------------------------------------------------------------
stanford_file = 'stanford_params.csv'

if os.path.exists(stanford_file):
    # 실제 파일이 있으면 불러오기
    driver_df = pd.read_csv(stanford_file)
    print(f"✅ '{stanford_file}' 정형 데이터 불러오기 성공!")
else:
    # 💡 [테스트용] 아직 다운로드 전이라면, 스탠포드 데이터와 똑같은 형태의 숫자 데이터를 즉석에서 만듭니다.
    print(f"⚠️ '{stanford_file}' 파일이 아직 없습니다. 스탠포드 형태의 [가상 정형 데이터]를 생성하여 테스트합니다.")
    time_seq = np.arange(0, 10, 0.1) # 0초부터 10초까지 0.1초 단위
    
    # 스탠포드 연구진이 추출해둔 얼굴 랜드마크 수치(Yaw, EAR 등)를 시뮬레이션
    driver_df = pd.DataFrame({
        'Time(sec)': time_seq,
        'EAR_Value': np.linspace(0.35, 0.15, len(time_seq)) + np.random.normal(0, 0.02, len(time_seq)), # 점점 눈 감음
        'Yaw_Ratio': np.linspace(1.0, 1.8, len(time_seq)) + np.random.normal(0, 0.05, len(time_seq)),   # 점점 고개 돌아감
        'Head_Status': ['Looking Right' if y > 1.5 else 'Forward' for y in np.linspace(1.0, 1.8, len(time_seq))],
        'Eye_Status': ['Closed' if e < 0.25 else 'Open' for e in np.linspace(0.35, 0.15, len(time_seq))]
    })

# -------------------------------------------------------------------
# [2] 도로 상황 데이터 (TTC) 로드 및 병합
# -------------------------------------------------------------------
print("⏳ 2. 차량 센서 기반 도로 위험도(TTC) 데이터를 병합합니다...")
# (실제 연구에서는 차량 센서 로그 CSV를 불러옵니다. 여기선 가상 생성)
road_df = pd.DataFrame({
    'Time(sec)': driver_df['Time(sec)'].values,
    'Speed(km/h)': np.random.normal(65, 2, len(driver_df)),
    'TTC(sec)': np.linspace(5.0, 1.2, len(driver_df)), # 5초에서 1.2초로 확 줄어듦 (충돌 임박)
    'Reaction_Delay(sec)': np.linspace(0.5, 1.5, len(driver_df))
})

# 핵심: 두 개의 정형 데이터를 시간축(0.1초) 기준으로 한 줄로 결합 (Data Fusion)
master_df = pd.merge_asof(driver_df.sort_values('Time(sec)'), road_df.sort_values('Time(sec)'), on='Time(sec)')

# 최종 데이터셋 저장
master_df.to_csv('final_master_dataset.csv', index=False)
print("✅ [성공] 영상 처리 없이 오직 '숫자'만으로 융합 데이터셋(final_master_dataset.csv) 구축 완료!\n")

# -------------------------------------------------------------------
# [3] 병합된 숫자 데이터를 확인
# -------------------------------------------------------------------
print("📊 [완성된 정형 데이터셋 미리보기 - 딥러닝 모델의 최종 입력값]")
print("-" * 80)
print(f"  시간  |   TTC   |  속도  | 눈 깜박임(EAR) | 고개 각도(Yaw) |  위험 상태")
print("-" * 80)

# 가장 위험한 마지막 5개 프레임 확인
for index, row in master_df.tail(5).iterrows():
    risk_tag = "🚨 위험 임박!" if row['TTC(sec)'] < 2.0 and row['Yaw_Ratio'] > 1.5 else "안전"
    print(f" {row['Time(sec)']:.1f}초 |  {row['TTC(sec)']:.2f}초 | {row['Speed(km/h)']:.0f}km/h |      {row['EAR_Value']:.3f}     |      {row['Yaw_Ratio']:.3f}     | {risk_tag}")
print("-" * 80)

print("\n🚀 이제 'python lstm_advanced.py'를 실행하면 이 숫자들만 쏙 빨아들여 AI가 즉시 위험도를 예측합니다!")