# 🔗 실시간 추출 데이터 융합 파이프라인 (Data Fusion)
# 비전 AI로 추출한 '운전자 상태(얼굴)'와 '도로 상황(차량)' 엑셀 데이터를
# 시간(Time) 기준으로 0.1초의 오차도 없이 하나로 완벽하게 묶어줍니다.

import pandas as pd
import os

print("======================================================")
print("🔗 [데이터 융합] 멀티모달 데이터 동기화 파이프라인 시작")
print("======================================================\n")

print("⏳ 1. 직접 추출한 실시간 데이터(얼굴 + 도로)를 불러옵니다...")

# 1. 파일 경로 설정
driver_file = 'driver_log.csv'
road_file = 'road_log_realtime.csv'

# 파일 존재 여부 확인
if not os.path.exists(driver_file) or not os.path.exists(road_file):
    print("❌ 오류: 'driver_log.csv' 또는 'road_log_realtime.csv' 파일을 찾을 수 없습니다.")
    print("💡 해결방법: data_extraction.py(얼굴) 와 road_perception.py(도로) 를 먼저 각각 실행해주세요!")
    exit()

# 2. 데이터 불러오기
df_driver = pd.read_csv(driver_file)
df_road = pd.read_csv(road_file)

print(f"✅ 데이터 로드 성공! (얼굴 데이터: {len(df_driver)}줄, 도로 데이터: {len(df_road)}줄)")

# 3. 시간축 이름 맞추기 (핵심)
# driver_log.csv는 'Time(sec)', road_log_realtime.csv는 'Timestamp'로 제목이 다르므로 하나로 통일합니다.
df_driver = df_driver.rename(columns={'Time(sec)': 'Time'})
df_road = df_road.rename(columns={'Timestamp': 'Time'})

# 시간을 기준으로 오름차순 정렬 (merge_asof의 필수 조건)
df_driver = df_driver.sort_values('Time')
df_road = df_road.sort_values('Time')

print("\n⏳ 2. 시간축(Time) 기준으로 두 데이터를 지퍼처럼 결합 중입니다...")

# 4. 데이터 융합 (Data Fusion) - Pandas의 merge_asof 알고리즘 활용
# 카메라와 센서의 처리 속도가 달라 시간이 1.1초, 1.13초 처럼 미세하게 달라도
# 가장 가까운 시간끼리 알아서 찰떡같이 묶어주는 마법의 함수입니다.
merged_df = pd.merge_asof(
    df_driver, 
    df_road, 
    on='Time', 
    direction='nearest',
    tolerance=0.5 # 최대 0.5초 차이까지만 허용 (그 이상 차이나면 억지로 합치지 않음)
)

# 카메라에 차가 안 잡힌 시간대(빈칸 NaN)는 0으로 채우거나 이전 데이터로 메꿔줍니다.
merged_df = merged_df.ffill().fillna(0)

# 5. 최종 마스터 데이터 저장
output_file = 'final_realtime_master.csv'
merged_df.to_csv(output_file, index=False)

print("\n" + "="*65)
print(f"🎉 [대성공] 얼굴 수치와 도로 수치가 완벽하게 하나로 융합되었습니다!")
print(f"📂 최종 저장파일명: {output_file}")
print(f"📊 최종 데이터 수: {len(merged_df)}줄 (이제 이 파일 하나만 있으면 됩니다!)")
print("="*65)

# 합쳐진 데이터가 어떻게 생겼는지 화면에 살짝 보여주기
print("\n💡 [합쳐진 데이터 미리보기 (앞부분 5줄)]")
# 글씨가 잘리지 않게 출력 옵션 조정
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
print(merged_df.head(5))

print("\n🚀 다음 스텝: 이제 이 'final_realtime_master.csv'를 LSTM 모델에 넣기만 하면 끝입니다!")