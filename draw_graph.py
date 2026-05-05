import pandas as pd
import matplotlib.pyplot as plt

# 1. 폰트 및 스타일 설정
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'Malgun Gothic' # 한글 깨짐 방지
plt.rcParams['axes.unicode_minus'] = False

# 2. 실제 CSV 데이터 불러오기
# (경로가 '01_Raw_Data/...' 라면 파일명 앞에 폴더명을 붙여주세요)
df_road = pd.read_csv('road_log_realtime.csv')
df_driver = pd.read_csv('driver_log.csv')

# 3. 진짜 타임스탬프 데이터 추출 (앞부분 15개 프레임만)
# 🚨 주의: CSV 파일 안에 시간이 기록된 컬럼 이름이 'Time'인지 'Timestamp'인지 확인 후 아래 이름을 수정해주세요!
time_col = 'Timestamp' 

road_time = df_road[time_col].head(15).tolist()
driver_time = df_driver[time_col].head(15).tolist()

# 4. 그래프 그리기 (이전과 동일)
plt.figure(figsize=(10, 4))

plt.scatter(road_time, [1]*len(road_time), color='royalblue', s=200, zorder=3, label='전방 도로 (YOLOv8)')
plt.plot(road_time, [1]*len(road_time), color='royalblue', linestyle='-', linewidth=2, alpha=0.5)

plt.scatter(driver_time, [0]*len(driver_time), color='crimson', s=200, zorder=3, label='실내 운전자 (MediaPipe)')
plt.plot(driver_time, [0]*len(driver_time), color='crimson', linestyle='-', linewidth=2, alpha=0.5)

# 어긋난 지점 붉은색 점선 연결
for r, d in zip(road_time, driver_time):
    plt.plot([r, d], [1, 0], color='gray', linestyle=':', linewidth=2)

# 꾸미기 및 고화질 저장
plt.yticks([0, 1], ['실내 웹캠\n(Driver)', '전방 블랙박스\n(Road)'], fontsize=12, fontweight='bold')
plt.xlabel('실제 타임스탬프 (초)', fontsize=13, fontweight='bold')
plt.title('이기종 센서 간 실제 시간 축 불일치 (FPS 차이)', fontsize=16, fontweight='bold', color='darkred', pad=15)
plt.legend(loc='center right', fontsize=11, frameon=True, shadow=True)

plt.tight_layout()
plt.savefig('real_time_sync_problem.png', dpi=300)
print("✅ 실제 데이터 기반의 'real_time_sync_problem.png' 그림이 생성되었습니다!")
plt.show()