# 🤖 운전자 안면 추적 
import cv2
import mediapipe as mp

print("⏳ AI 모델을 불러오는 중입니다... (안정화 버전)")

# MediaPipe 초기화 
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

video_path = "01_Raw_Data/face_test.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ 영상을 열 수 없습니다. 파일 이름을 확인해주세요.")
    exit()

print("✅ 성공! AI 얼굴 추적을 시작합니다. (종료: 'q')")

cv2.namedWindow("AI Face Tracking", cv2.WINDOW_NORMAL)
cv2.resizeWindow("AI Face Tracking", 800, 600)

while cap.isOpened():
    success, image = cap.read()
    if not success:
        break
    
    # BGR을 RGB로 변환
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(image_rgb)
    
    # 얼굴 랜드마크 그리기
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            mp_drawing.draw_landmarks(
                image=image, 
                landmark_list=face_landmarks, 
                connections=mp_face_mesh.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style()
            )
                
    cv2.imshow('AI Face Tracking', image)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()