# 🤖 데이터 융합 파이프라인 (논문 파이프라인 Step 2)
# 운전자 얼굴 데이터(기존 CSV)와 가상의 도로 데이터(TTC, 속도, 반응지연)를 시간축 기준으로 병합합니다.

import pandas as pd
import numpy as np

print("⏳ 1. 데이터 병합(Data Fusion) 파이프라인을 시작합니다...")

# 1.'운전자 데이터' 불러오기
try:
    driver_df = pd.read_csv('driver_log.csv')
    print("✅ 'driver_log.csv' (운전자 상태) 불러오기 성공!")
except FileNotFoundError:
    print("❌ 'driver_log.csv' 파일이 없습니다. data_extraction.py를 먼저 실행해주세요!")
    exit()

# 2. 가상의 '도로 상황(ADAS) 데이터' 생성하기 (블랙박스가 있다고 가정)
print("✅ 가상의 'road_log_dummy.csv' (전방 도로 상황) 생성 중...")
np.random.seed(42) # 결과 고정을 위한 시드
road_time = driver_df['Timestamp'].values

# 가짜 속도: 시속 60~65km 사이
mock_speed = np.random.normal(63, 2, len(road_time))
# 가짜 TTC(충돌 예상 시간): 처음엔 5초(안전)이다가 뒤로 갈수록 1.5초(위험)로 줄어들게 연출
mock_ttc = np.linspace(5.0, 1.5, len(road_time)) + np.random.normal(0, 0.1, len(road_time))
# 💡 [추가됨] 가짜 반응 지연 시간(Reaction Delay): 평소엔 0.5초 내외, 뒤로 갈수록 딴짓하느라 1.3초 이상으로 느려짐
mock_reaction_delay = np.linspace(0.5, 1.3, len(road_time)) + np.random.normal(0, 0.05, len(road_time))

road_df = pd.DataFrame({
    'Timestamp': road_time,
    'Speed(km/h)': mock_speed,
    'TTC(sec)': mock_ttc,
    'Reaction_Delay(sec)': mock_reaction_delay
})
# 가짜 도로 데이터도 구경할 수 있게 저장해줍니다.
road_df.to_csv('road_log_dummy.csv', index=False)


# 3. 🌟 논문의 핵심 기술: 시간축 동기화 (Time-Sync) 🌟
print("⏳ 2. 두 데이터를 0.1초 단위 시간에 맞춰 하나로 결합합니다 (merge_asof)...")
# pandas의 merge_asof는 센서들의 시간 오차가 살짝 있어도 가장 가까운 시간끼리 완벽하게 묶어주는 마법의 함수입니다.
# 💡 수정됨: 'Time(sec)' -> 'Timestamp'로 일괄 변경 완료
final_merged_df = pd.merge_asof(
    driver_df.sort_values('Timestamp'), 
    road_df.sort_values('Timestamp'), 
    on='Timestamp'
)

# 4. 최종 X 벡터(배열) 추출 준비
print("\n🎉 [융합 완료] 최종 X 벡터의 형태가 완성되었습니다!")
print("-" * 75)
print(f"X = [ TTC,  Speed,  EAR(눈),  Yaw(고개),  Reaction(반응지연) ]")
print("-" * 75)

# 합쳐진 데이터 중 앞에서부터 5개, 뒤에서부터 5개의 상황을 보여줍니다.
for index, row in final_merged_df.head(5).iterrows():
    # 초반부 (안전한 상황 연출)
    x_vector = f"[{row['TTC(sec)']:.2f}, {row['Speed(km/h)']:.1f}, {row['EAR_Value']:.3f}, {row['Yaw_Ratio']:.3f}, {row['Reaction_Delay(sec)']:.2f}]"
    print(f"[{row['Timestamp']:.2f}초] {x_vector} -> 도로 안전, 운전자 상태 좋음")

print(" ... (중략) ... ")

for index, row in final_merged_df.tail(5).iterrows():
    # 후반부 (위험한 상황 연출)
    x_vector = f"[{row['TTC(sec)']:.2f}, {row['Speed(km/h)']:.1f}, {row['EAR_Value']:.3f}, {row['Yaw_Ratio']:.3f}, {row['Reaction_Delay(sec)']:.2f}]"
    print(f"[{row['Timestamp']:.2f}초] {x_vector} -> 🚨 TTC 감소 & 반응 지연! (High Risk)")

print("-" * 75)

# 최종 완성된 마스터 엑셀 파일 저장
final_merged_df.to_csv('final_master_dataset.csv', index=False)
print("💾 최종 결합된 데이터가 'final_master_dataset.csv'로 저장되었습니다!")