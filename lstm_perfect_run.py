# 🧠 최종 검증용 LSTM 인공지능 학습 코드 (초강력 에러 방지 버전)
# 생성된 완벽한 가상 데이터(perfect_integrated_dataset.csv)를 학습하여
# 우리 논문의 아이디어가 실제로 훌륭하게 작동함을 증명합니다.

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import os

print("======================================================")
print("🚀 [자율주행 위험 예측 AI] 딥러닝 학습 파이프라인 시작 🚀")
print("======================================================\n")

# 1. 완벽한 데이터셋 불러오기
file_path = 'perfect_integrated_dataset.csv'
if not os.path.exists(file_path):
    print(f"❌ '{file_path}' 파일이 없습니다. generate_perfect_dataset.py를 먼저 실행해주세요!")
    exit()

df = pd.read_csv(file_path)
print(f"✅ 데이터 로드 성공! 총 {len(df)}개의 0.1초 단위 주행 프레임을 분석합니다.")

# --- 🛠️ [에러 완벽 방지] 엑셀 제목(컬럼) 동적 감지 로직 ---
if 'Risk_Level' not in df.columns:
    print(f"❌ 엑셀에 'Risk_Level'(정답지)이 없습니다. generate_perfect_dataset.py를 다시 돌려주세요!")
    exit()

# AI가 이상적으로 원하는 컬럼 리스트
expected_cols = ['Vehicle_Speed', 'Acceleration_X', 'TTC(sec)', 'Head_Yaw', 'Head_Pitch', 'EAR_Value']

# 💡 핵심: 엑셀 파일에 '실제로 존재하는' 컬럼만 쏙쏙 골라내서 에러를 원천 차단!
feature_cols = [c for c in expected_cols if c in df.columns]

if len(feature_cols) == 0:
    print(f"❌ 엑셀 파일 안에 학습할 재료(속도, TTC 등)가 없습니다.")
    print(f"현재 엑셀에 있는 제목들: {df.columns.tolist()}")
    print("💡 해결방법: 'generate_perfect_dataset.py'를 다시 실행해서 엑셀을 새로 만들어주세요.")
    exit()

print(f"📊 최종 학습 변수 ({len(feature_cols)}개): {feature_cols}")
# -----------------------------------------------------------

# 2. AI 학습용 데이터 분리
features = df[feature_cols].values
labels = df['Risk_Level'].values

# 데이터 스케일링 (정규화)
scaler = MinMaxScaler()
features_scaled = scaler.fit_transform(features)

# LSTM용 시계열(Sequence) 데이터 생성 (과거 5개 프레임 = 0.5초의 흐름을 묶어서 판단)
seq_length = 5
X_seq, y_seq = [], []
for i in range(len(features_scaled) - seq_length):
    X_seq.append(features_scaled[i : i + seq_length])
    y_seq.append(labels[i + seq_length])

X_seq = np.array(X_seq)
y_seq = np.array(y_seq)

# 훈련용(80%)과 시험용(20%) 데이터 나누기
X_train, X_test, y_train, y_test = train_test_split(X_seq, y_seq, test_size=0.2, random_state=42)

# 파이토치 텐서로 변환
X_train_t = torch.FloatTensor(X_train)
y_train_t = torch.LongTensor(y_train)
X_test_t = torch.FloatTensor(X_test)
y_test_t = torch.LongTensor(y_test)

# 3. 인공지능(LSTM) 모델 구조 정의
class ThesisLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(ThesisLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)
        
    def forward(self, x):
        out, _ = self.lstm(x)
        # 0.5초 흐름 중 가장 마지막 시점의 판단 결과를 출력
        return self.fc(out[:, -1, :])

model = ThesisLSTM(input_size=len(feature_cols), hidden_size=32, num_classes=3)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# 4. 인공지능 학습 시작!
print("\n🤖 AI가 [운전자 상태 + 도로 상황] 융합 패턴을 학습 중입니다...")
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

# 5. 최종 성능 평가
model.eval()
with torch.no_grad():
    test_outputs = model(X_test_t)
    _, predicted = torch.max(test_outputs.data, 1)
    accuracy = (predicted == y_test_t).sum().item() / len(y_test_t)

print("\n" + "="*54)
print(f"🎉 [학습 완료] AI 최종 예측 정확도: {accuracy * 100:.2f}% 🎉")
print("="*54)

# 6. 디펜스용 가상 시나리오 실시간 테스트
print("\n🚨 [실시간 위급 상황 대입 테스트]")
print("상황: 시속 70km, TTC 1.8초(충돌 직전), 고개 돌아감(딴짓), 눈 감음")

# --- 🛠️ [에러 완벽 방지] 현재 엑셀 컬럼에 맞춰 위급 상황 배열 동적 생성 ---
extreme_dict = {
    'Vehicle_Speed': 70.0,
    'Acceleration_X': -3.0,
    'TTC(sec)': 1.8,
    'Head_Yaw': 30.0,
    'Head_Pitch': 20.0,
    'EAR_Value': 0.18
}
# 실제 존재하는 컬럼의 수치만 가져와서 프레임 생성
single_frame = [extreme_dict[col] for col in feature_cols]
# LSTM은 5프레임의 흐름을 보므로, 같은 상황을 5번 복사하여 흐름 구성
extreme_scenario = np.array([single_frame] * 5)
# ---------------------------------------------------------------------

scenario_scaled = scaler.transform(extreme_scenario)
scenario_tensor = torch.FloatTensor(scenario_scaled).unsqueeze(0)

model.eval()
with torch.no_grad():
    out = model(scenario_tensor)
    probs = torch.nn.functional.softmax(out, dim=1).numpy()[0]
    _, pred_risk = torch.max(out.data, 1)

risk_map = {0: "안전 (Low) 🟢", 1: "주의 (Medium) 🟡", 2: "위급 (High) 🔴 - 강제 제어권 회수!"}
print(f"📊 AI 확률 분석: Low {probs[0]*100:.1f}% | Mid {probs[1]*100:.1f}% | High {probs[2]*100:.1f}%")
print(f"👉 AI 최종 명령: {risk_map[pred_risk.item()]}\n")