# 🤖 운전자 상태 수치화 및 CSV 저장 코드 (논문 파이프라인 Step 1)
# 영상의 랜드마크에서 '눈 감음'과 '고개 돌림'을 숫자로 계산하여 엑셀(CSV)로 저장합니다.

import cv2
import mediapipe as mp
import math
import csv
import time

print("⏳ 데이터 추출 AI를 준비 중입니다...")

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# --- 💡 수학적 계산 함수들 ---
# 두 점 사이의 거리를 구하는 함수
def get_dist(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)

# 1. 눈 깜박임 비율 (EAR: Eye Aspect Ratio) 계산 함수
def get_ear(landmarks):
    # 왼쪽 눈의 핵심 랜드마크 6개 좌표
    p1 = landmarks[33]
    p2 = landmarks[160]
    p3 = landmarks[158]
    p4 = landmarks[133]
    p5 = landmarks[153]
    p6 = landmarks[144]
    
    # 세로 거리 (눈이 감기면 이 값이 0에 가까워짐)
    ver1 = get_dist(p2, p6)
    ver2 = get_dist(p3, p5)
    # 가로 거리
    hor = get_dist(p1, p4)
    
    # EAR 공식
    ear = (ver1 + ver2) / (2.0 * hor)
    return ear

# 2. 고개 방향 (Yaw) 비율 계산 함수
def get_head_yaw(landmarks):
    nose = landmarks[1]       # 코끝
    left_cheek = landmarks[234] # 왼쪽 볼
    right_cheek = landmarks[454]# 오른쪽 볼
    
    dist_left = get_dist(nose, left_cheek)
    dist_right = get_dist(nose, right_cheek)
    
    # 왼쪽 볼과 오른쪽 볼의 거리 비율 계산
    ratio = dist_left / (dist_right + 1e-6)
    return ratio
# -----------------------------

video_path = "01_Raw_Data/face_test.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ 영상을 열 수 없습니다.")
    exit()

# 📝 CSV 파일(엑셀) 생성 및 기록 준비
csv_filename = "driver_log.csv"
with open(csv_filename, mode='w', newline='') as file:
    writer = csv.writer(file)
    # 엑셀의 첫 번째 줄(헤더) 작성
    writer.writerow(['Time(sec)', 'EAR_Value', 'Eye_Status', 'Yaw_Ratio', 'Head_Status'])

    print(f"✅ 추출 시작! 결과가 '{csv_filename}' 파일에 실시간으로 저장됩니다.")
    
    cv2.namedWindow("Data Extraction", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Data Extraction", 800, 600)
    
    start_time = time.time()

    while cap.isOpened():
        success, image = cap.read()
        if not success:
            break
            
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(image_rgb)
        
        # 기본값 설정
        ear = 0.0
        eye_status = "Open"
        yaw_ratio = 1.0
        head_status = "Forward"
        
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                landmarks = face_landmarks.landmark
                
                # 1. 눈 감음 판단 (EAR 수치가 0.25 이하면 감은 것으로 간주)
                ear = get_ear(landmarks)
                if ear < 0.25:
                    eye_status = "Closed (Danger)"
                    
                # 2. 고개 방향 판단 (비율이 1.5 이상이거나 0.6 이하면 딴짓으로 간주)
                yaw_ratio = get_head_yaw(landmarks)
                if yaw_ratio > 1.5:
                    head_status = "Looking Right"
                elif yaw_ratio < 0.6:
                    head_status = "Looking Left"

                # 화면에 숫자와 상태를 예쁘게 텍스트로 띄우기
                color_eye = (0, 0, 255) if "Closed" in eye_status else (0, 255, 0)
                color_head = (0, 0, 255) if "Looking" in head_status else (0, 255, 0)
                
                cv2.putText(image, f'EAR: {ear:.2f} [{eye_status}]', (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color_eye, 3)
                cv2.putText(image, f'Yaw: {yaw_ratio:.2f} [{head_status}]', (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color_head, 3)

        # 💾 계산된 숫자들을 CSV 파일에 한 줄씩 기록!
        current_time = round(time.time() - start_time, 2)
        writer.writerow([current_time, round(ear, 3), eye_status, round(yaw_ratio, 3), head_status])
        
        cv2.imshow('Data Extraction', image)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
print(f"\n🎉 완료! 왼쪽 파일 목록에서 '{csv_filename}' 엑셀 파일을 클릭해 열어보세요!")