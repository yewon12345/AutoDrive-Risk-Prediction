# 🤖 운전자 안면 추적 및 랜드마크 추출 (DMS 초정밀 경로 버전)
import cv2
import time
import sys

# --- 💡 [최종 해결책] 윈도우 환경 경로 에러 방지를 위한 직접 호출 로직 ---
try:
    # 1순위: 가장 명시적인 내부 경로 시도
    import mediapipe.python.solutions.face_mesh as mp_face_mesh
    import mediapipe.python.solutions.drawing_utils as mp_drawing
    import mediapipe.python.solutions.drawing_styles as mp_drawing_styles
    print("✅ 라이브러리 경로 1단계 인식 성공!")
except (ImportError, AttributeError):
    try:
        # 2순위: 표준 솔루션 경로 시도
        from mediapipe import solutions
        mp_face_mesh = solutions.face_mesh
        mp_drawing = solutions.drawing_utils
        mp_drawing_styles = solutions.drawing_styles
        print("✅ 라이브러리 경로 2단계 인식 성공!")
    except (ImportError, AttributeError):
        # 3순위: 강제 접근 방식
        import mediapipe as mp
        mp_face_mesh = mp.solutions.face_mesh
        mp_drawing = mp.solutions.drawing_utils
        mp_drawing_styles = mp.solutions.drawing_styles
        print("✅ 라이브러리 경로 3단계 인식 성공!")
# -----------------------------------------------------------------

print("⏳ AI 모델을 불러오는 중입니다...")

# 얼굴 그물망 설정 (Face Mesh)
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True, 
    min_detection_confidence=0.5, 
    min_tracking_confidence=0.5
)

# 테스트 영상 경로
video_path = "01_Raw_Data/face_test.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"❌ '{video_path}' 영상을 열 수 없습니다. 경로를 확인해주세요.")
    exit()

print("✅ AI 운전자 얼굴 추적을 시작합니다! (종료: 'q' 입력)")

# 화면 크기 조절
cv2.namedWindow("AI Face Tracking", cv2.WINDOW_NORMAL)
cv2.resizeWindow("AI Face Tracking", 800, 600)

pTime = 0

while cap.isOpened():
    success, image = cap.read()
    if not success:
        print("\n🎬 영상 재생이 완료되었습니다.")
        break

    # AI 처리를 위해 RGB 변환
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(image_rgb)
    
    # 특징점 그리기
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            # 얼굴 그물망(Mesh) 그리기
            mp_drawing.draw_landmarks(
                image=image,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style())
            
            # 얼굴 윤곽선 강조
            mp_drawing.draw_landmarks(
                image=image,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style())

    # FPS 계산 및 표시
    cTime = time.time()
    fps = 1 / (cTime - pTime) if (cTime - pTime) > 0 else 0
    pTime = cTime
    cv2.putText(image, f'FPS: {int(fps)}', (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)

    cv2.imshow('AI Face Tracking', image)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()