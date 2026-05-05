# 🛣️ 도로 상황 특징 추출기 (Road Perception Pipeline)
# 'road_test.mp4' 영상을 비전 AI(YOLOv8)로 분석하여,
# 앞차와의 거리 대용값(Max Area)과 교통 밀도(Vehicle Count)를 추출합니다.

import cv2
import pandas as pd
import time
import os

# 💡 최신 비전 AI 모델인 YOLOv8 사용 
try:
    from ultralytics import YOLO
    print("✅ YOLOv8 라이브러리를 성공적으로 로드했습니다.")
except ImportError:
    print("❌ 오류: ultralytics 라이브러리가 없습니다.")
    print("💡 해결방법: 터미널에 'pip install ultralytics'를 입력하여 설치해주세요.")
    exit()

# 1. 경로 설정
BASE_DIR = '01_Raw_Data'
video_path = os.path.join(BASE_DIR, 'road_test.mp4')
output_csv_path = 'road_log_realtime.csv' # 우리가 직접 뽑은 도로 데이터가 저장될 곳

print("⏳ 1. 도로 영상 특징 추출 파이프라인을 가동합니다...")

# 파일 확인
if not os.path.exists(video_path):
    print(f"❌ 오류: '{video_path}' 영상을 찾을 수 없습니다. 경로를 확인해주세요.")
    exit()

# [중요] 프리트레인된 YOLOv8 모델 로드 (가장 가벼운 nano 버전 사용)
# 차량(Car), 트럭(Truck), 버스(Bus) 등을 기본적으로 인식합니다.
model = YOLO('yolov8n.pt') 

# 영상 열기
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print(f"❌ 오류: 영상을 열 수 없습니다.")
    exit()

# 영상 정보 가져오기 (FPS, 전체 프레임 수)
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"✅ 영상 로드 성공: {fps:.2f} FPS | 총 {total_frames} 프레임")

# 데이터를 담을 리스트
road_data_list = []

# 2. 영상 프레임 루프 (추출 시작)
frame_count = 0
start_time = time.time()

print("\n🤖 AI가 도로 영상을 분석하여 특징을 추출하는 중입니다...")
print("(창이 뜨면 분석 과정을 실시간으로 확인할 수 있습니다. 종료하려면 'q'를 누르세요)")

# 논문 규격에 맞게 0.1초 단위로 분석하기 위해 프레임을 건너뜁니다.
skip_frames = int(fps / 10) # 예: 30fps라면 3프레임당 1번 분석

# --- 💡 (수정된 부분) 영상 창 크기를 아담하게 조절 ---
cv2.namedWindow("Road Perception Pipeline (ADAS)", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Road Perception Pipeline (ADAS)", 800, 600) # 가로 800, 세로 600 사이즈 고정
# ----------------------------------------------------

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_count += 1
    
    # 0.1초 단위가 아니면 스킵
    if frame_count % skip_frames != 0:
        continue
    
    # --- 🌟 비전 AI 핵심 루프 ---
    # YOLOv8로 차량 객체 탐지 수행
    # classes=[2, 3, 5, 7] 은 YOLO 기본 클래스 중 car, motorcycle, bus, truck 만 탐지하겠다는 뜻
    results = model(frame, verbose=False, classes=[2, 3, 5, 7]) 
    
    # 이번 프레임의 타임스탬프 계산 (초 단위)
    current_timestamp = frame_count / fps
    
    # [특징 추출 1] 현재 교통 밀도 (차량 수)
    vehicle_count = 0
    max_area = 0 # 가장 큰 차량의 크기 (TTC 대용값)
    
    # 탐지된 결과 분석
    for result in results:
        boxes = result.boxes
        vehicle_count = len(boxes) # 탐지된 박스 개수 = 차량 수
        
        # [특징 추출 2] 앞차와의 거리 대용값 계산 (가장 큰 박스 찾기)
        # 카메라에 가장 크게 잡힌 차가 보통 가장 가까운 차입니다.
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0] # 박스 좌표
            area = (x2 - x1) * (y2 - y1) # 박스 면적
            if area > max_area:
                max_area = int(area)

    # 추출된 특징 데이터를 리스트에 추가
    # 나중에 DMS(얼굴) 데이터와 합칠 때 Timestamp를 기준으로 사용합니다.
    road_data_list.append({
        'Timestamp': round(current_timestamp, 1), # 0.1초 단위 반올림
        'Vehicle_Count': vehicle_count,
        'Max_Vehicle_Area': max_area # 면적이 클수록 가깝다는 의미 (위험도 증가)
    })
    
    # --- 📺 시각화 (Demos/Defense용) ---
    # 원본 영상 위에 AI 탐지 결과를 그려서 보여줍니다.
    annotated_frame = results[0].plot() # YOLO 기본 플롯 함수 사용
    
    # 우리만의 ADAS 정보 추가 (글씨 크기 및 굵기 대폭 확대, 줄 간격 넓힘)
    cv2.putText(annotated_frame, f"Time: {current_timestamp:.1f}s", (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (0, 255, 0), 6)
    cv2.putText(annotated_frame, f"Vehicles: {vehicle_count}", (30, 190), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (0, 0, 255), 6)
    cv2.putText(annotated_frame, f"Max Area: {max_area}", (30, 290), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (255, 0, 0), 6)

    cv2.imshow("Road Perception Pipeline (ADAS)", annotated_frame)
    
    # 진행 상황 출력 (10초마다)
    if int(current_timestamp) % 10 == 0 and int(current_timestamp * 10) % 10 == 0:
         print(f"   ▶ 분석 중... {current_timestamp:.1f}초 경과 ({int(frame_count/total_frames*100)}%)")

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 3. 데이터 저장 및 정리
cap.release()
cv2.destroyAllWindows()

print("\n" + "="*60)
print(f"🎉 [추출 완료] 도로 영상에서 특징 추출을 끝마쳤습니다!")

# 리스트를 엑셀(CSV) 파일로 변환
road_df = pd.DataFrame(road_data_list)
road_df.to_csv(output_csv_path, index=False)

print(f"📂 저장파일명: {output_csv_path}")
print(f"📊 데이터 수: {len(road_df)}줄 (0.1초 단위 타임스탬프 완료)")
print("="*60)

end_time = time.time()
print(f"\n🚀 총 소요 시간: {end_time - start_time:.1f}초")
print("💡 이 CSV 파일을 나중에 'real_fusion_final.py'에")
print("   'road_lane.csv' 대용으로 넣고 합치시면 됩니다!")