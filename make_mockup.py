import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

# 1. 폰트 설정 (한글 깨짐 방지)
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# 2. 검은색 배경 생성 (웹캠/블랙박스 화면 느낌)
fig, ax = plt.subplots(figsize=(10, 6))
ax.imshow(np.zeros((600, 1000, 3)), cmap='gray') # 어두운 배경
ax.axis('off') # 축 숨기기

# 3. 운전자 얼굴 인식(Bounding Box) 연출
# (가상의 운전자 얼굴이 있다고 가정하고 빨간 점선 박스 그리기)
rect = patches.Rectangle((350, 150), 300, 300, linewidth=3, edgecolor='red', facecolor='none', linestyle='dashed')
ax.add_patch(rect)
ax.text(350, 130, 'Face Detected (MediaPipe)', color='red', fontsize=12, fontweight='bold')

# 4. 좌측 상단: 시스템 상태
ax.text(30, 50, '▶ System Status: ACTIVE', color='cyan', fontsize=14, fontweight='bold')
ax.text(30, 90, '▶ Model: LSTM Risk Predictor', color='lime', fontsize=12)

# 5. 우측: 융합 데이터 (Sensor Fusion Data)
ax.text(700, 50, '[ 통합 시계열 데이터 ]', color='white', fontsize=14, fontweight='bold')
ax.text(700, 90, 'Speed : 66.8 km/h', color='yellow', fontsize=13)
ax.text(700, 130, 'TTC   : 1.49 sec [!] ', color='red', fontsize=13, fontweight='bold')
ax.text(700, 170, 'EAR   : 0.12 (Closed)', color='red', fontsize=13, fontweight='bold')
ax.text(700, 210, 'Yaw   : 0.51', color='white', fontsize=13)

# 6. 하단: 강렬한 위험 경고 배너
banner = patches.Rectangle((100, 480), 800, 80, linewidth=0, facecolor='red', alpha=0.8)
ax.add_patch(banner)
ax.text(500, 520, '🚨 [경고] 졸음 및 전방 충돌 위험! (HIGH RISK) 🚨',
        color='white', fontsize=20, fontweight='bold', ha='center', va='center')

# 7. 이미지 저장 및 출력
plt.tight_layout()
plt.savefig('final_demo_mockup.png', dpi=300, bbox_inches='tight', pad_inches=0)
print("✅ 'final_demo_mockup.png' 예상도 생성 완료!")
plt.show()