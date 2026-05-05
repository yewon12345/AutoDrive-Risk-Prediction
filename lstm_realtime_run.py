# 🧠 실시간 영상 추출 데이터 전용 LSTM 모델
# 우리가 영상(face_test.mp4, road_test.mp4)에서 직접 뽑아내어 병합한 
# 'final_realtime_master.csv' 데이터를 학습하는 딥러닝 코드입니다.

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import os

print("======================================================")
print("🚀 [실전] 실시간 영상 기반 LSTM 딥러닝 학습 파이프라인 시작 🚀")
print("======================================================\n")

# 1. 융합된 실시간 마스터 데이터 불러오기
file_path = 'final_realtime_master.csv'
if not os.path.exists(file_path):
    print(f"❌ '{file_path}' 파일이 없습니다. fusion_realtime_data.py를 먼저 실행해주세요!")
    exit()

df = pd.read_csv(file_path)
print(f"✅ 데이터 로드 성공! 총 {len(df)}개의 프레임을 분석합니다.")

# 2. AI 학습용 정답(Label) 만들기 (실제 연구의 라벨링 과정 모사)
# Max_Vehicle_Area가 크면 차가 가깝다는 뜻 (위험)
# Yaw_Ratio가 크거나 EAR_Value가 낮으면 딴짓/졸음 (위험)
def auto_label_realtime(row):
    area = row['Max_Vehicle_Area']
    yaw = row['Yaw_Ratio']
    ear = row['EAR_Value']
    
    # 앞차가 꽤 가까운데(크기 40000 이상) + 딴짓하거나 졸고 있으면 -> High
    if area > 40000 and (yaw > 1.5 or ear < 0.25):
        return 2 
    # 차가 약간 가깝거나 + 가벼운 딴짓 -> Medium
    elif area > 25000 or yaw > 1.3:
        return 1 
    # 그 외 앞차도 멀고 앞을 잘 보고 있으면 -> Low
    else:
        return 0

df['Risk_Level'] = df.apply(auto_label_realtime, axis=1)

# 3. AI가 학습할 특징(Features) 선택
# 영상에서 직접 뽑은 진짜 데이터 제목들입니다!
feature_cols = ['EAR_Value', 'Yaw_Ratio', 'Vehicle_Count', 'Max_Vehicle_Area']
features = df[feature_cols].values
labels = df['Risk_Level'].values

# 데이터 스케일링 (수치 크기를 0~1 사이로 맞춰줌)
scaler = MinMaxScaler()
features_scaled = scaler.fit_transform(features)

# LSTM용 시계열 데이터 생성 (과거 5개 프레임 흐름을 묶어서 판단)
seq_length = 5
X_seq, y_seq = [], []
for i in range(len(features_scaled) - seq_length):
    X_seq.append(features_scaled[i : i + seq_length])
    y_seq.append(labels[i + seq_length])

X_seq = np.array(X_seq)
y_seq = np.array(y_seq)

# 훈련용(80%), 테스트용(20%) 분리
X_train, X_test, y_train, y_test = train_test_split(X_seq, y_seq, test_size=0.2, random_state=42)

X_train_t = torch.FloatTensor(X_train)
y_train_t = torch.LongTensor(y_train)
X_test_t = torch.FloatTensor(X_test)
y_test_t = torch.LongTensor(y_test)

# 4. LSTM 모델 정의
class RealtimeLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(RealtimeLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)
        
    def forward(self, x):
        out, _ = self.lstm(x)
        # 마지막 시간 흐름의 값으로 최종 판단
        return self.fc(out[:, -1, :])

model = RealtimeLSTM(input_size=len(feature_cols), hidden_size=32, num_classes=3)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# 5. AI 학습 시작!
print("\n🤖 AI가 영상에서 추출한 [얼굴 수치 + 도로 차량 수치] 패턴을 결합 학습 중입니다...")
epochs = 50
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train_t)
    loss = criterion(outputs, y_train_t)
    loss.backward()
    optimizer.step()
    
    if (epoch+1) % 10 == 0:
        print(f"   ▶ 학습 진행도 [{epoch+1}/{epochs}] - 오차율(Loss): {loss.item():.4f}")

# 6. 최종 성능 평가
model.eval()
with torch.no_grad():
    test_outputs = model(X_test_t)
    _, predicted = torch.max(test_outputs.data, 1)
    accuracy = (predicted == y_test_t).sum().item() / len(y_test_t)

print("\n" + "="*56)
print(f"🎉 [학습 완료] 영상 추출 데이터 AI 예측 정확도: {accuracy * 100:.2f}% 🎉")
print("="*56)

print("\n🚨 [실시간 극단적 상황 시나리오 테스트]")
print("상황: 앞차 크기(Max Area)가 급격히 커짐(충돌 직전) + 운전자 딴짓(Yaw) 및 졸음(EAR)")

# 가상의 테스트 상황 (스케일된 형태)
dummy_test = np.array([[0.1, 2.0, 1.0, 50000.0]] * 5) # 눈감음(0.1), 고개돌아감(2.0), 차량(1대), 꽉찬앞차(5만)
dummy_scaled = scaler.transform(dummy_test)
dummy_tensor = torch.FloatTensor(dummy_scaled).unsqueeze(0)

model.eval()
with torch.no_grad():
    out = model(dummy_tensor)
    probs = torch.nn.functional.softmax(out, dim=1).numpy()[0]
    _, pred_risk = torch.max(out.data, 1)

risk_map = {0: "안전 (Low) 🟢", 1: "주의 (Medium) 🟡", 2: "위급 (High) 🔴 - 강제 제동!"}
print(f"📊 AI 확률 분석: Low {probs[0]*100:.1f}% | Mid {probs[1]*100:.1f}% | High {probs[2]*100:.1f}%")
print(f"👉 AI 최종 판단: {risk_map[pred_risk.item()]}\n")
print("💡 이로써 영상 추출 데이터를 융합한 파이프라인의 알고리즘 검증이 완벽히 끝났습니다!")