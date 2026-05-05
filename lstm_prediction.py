# 🧠 LSTM 시계열 기반 위험도 예측 모델 (논문 핵심 AI)
# 과거의 흐름(Sequence)을 기억하여 다가올 위험을 능동적으로 예측합니다.

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

print("⏳ 1. 데이터 불러오기 및 딥러닝 환경 세팅 중...")

# 1. 데이터 불러오기 및 라벨링 (이전과 동일)
try:
    df = pd.read_csv('driver_log.csv')
except FileNotFoundError:
    print("❌ 'driver_log.csv' 파일이 없습니다. 먼저 데이터 추출을 진행해주세요.")
    exit()

def assign_risk(row):
    if "Closed" in row['Eye_Status']: return 2      # High (위험)
    elif "Looking" in row['Head_Status']: return 1  # Medium (주의)
    else: return 0                                  # Low (안전)

df['Risk_Level'] = df.apply(assign_risk, axis=1)

# 2. 🌟 LSTM을 위한 데이터 변환 (가장 중요한 부분)
# LSTM은 단순한 1줄짜리 데이터가 아니라, [과거 n개의 흐름]을 묶어서 봐야 합니다.
seq_length = 3  # 과거 3개(0.3초)의 데이터를 하나의 흐름(Sequence)으로 묶음

features = df[['EAR_Value', 'Yaw_Ratio']].values
labels = df['Risk_Level'].values

# 데이터 정규화 (0~1 사이로 숫자 스케일 맞추기 - 딥러닝 필수 과정)
scaler = MinMaxScaler()
features_scaled = scaler.fit_transform(features)

X_seq, y_seq = [], []
for i in range(len(features_scaled) - seq_length):
    X_seq.append(features_scaled[i : i + seq_length]) # 3개씩 묶어서 저장
    y_seq.append(labels[i + seq_length])              # 그 다음 순간의 정답

X_seq = np.array(X_seq)
y_seq = np.array(y_seq)

# 학습용 / 테스트용 데이터 나누기 (8:2)
X_train, X_test, y_train, y_test = train_test_split(X_seq, y_seq, test_size=0.2, random_state=42)

# PyTorch가 좋아하는 텐서(Tensor) 형태로 변환
X_train_t = torch.FloatTensor(X_train)
y_train_t = torch.LongTensor(y_train)
X_test_t = torch.FloatTensor(X_test)
y_test_t = torch.LongTensor(y_test)

# 3. 🧠 LSTM 신경망 모델 설계 (논문 아키텍처)
class DriverRiskLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(DriverRiskLSTM, self).__init__()
        # 과거를 기억하는 LSTM 층
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        # 최종 판단을 내리는 출력 층
        self.fc = nn.Linear(hidden_size, num_classes)
        
    def forward(self, x):
        # x 형태: (배치크기, 시퀀스길이, 특징개수)
        lstm_out, (h_n, c_n) = self.lstm(x)
        # 가장 마지막 시점(h_n)의 기억만 가져와서 최종 판단
        final_output = self.fc(h_n[-1])
        return final_output

# 모델 생성: 입력특징 2개(EAR, Yaw), 은닉층 16개, 출력클래스 3개(Low, Mid, High)
model = DriverRiskLSTM(input_size=2, hidden_size=16, num_classes=3)
criterion = nn.CrossEntropyLoss() # 다중 분류용 오차 함수 (내부에 Softmax 포함)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01) # 최적화 도구

# 4. 🏋️‍♂️ AI 모델 훈련 시작
print("\n🤖 2. LSTM 딥러닝 모델이 '시간적 맥락(Context)'을 학습합니다...")
epochs = 30 # 데이터를 30번 반복해서 공부함
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    
    outputs = model(X_train_t)
    loss = criterion(outputs, y_train_t)
    loss.backward()
    optimizer.step()
    
    if (epoch+1) % 10 == 0:
        print(f"   ▶ Epoch [{epoch+1}/{epochs}], 오차(Loss): {loss.item():.4f}")

# 5. 🎯 학습된 모델 테스트 (정확도 확인)
model.eval()
with torch.no_grad():
    test_outputs = model(X_test_t)
    # 가장 확률이 높은(Softmax) 클래스를 선택
    _, predicted = torch.max(test_outputs.data, 1)
    accuracy = (predicted == y_test_t).sum().item() / len(y_test_t)

print(f"\n🎉 딥러닝 학습 완료! 👉 LSTM 예측 정확도: {accuracy * 100:.2f}%\n")

# 6. 가상 시계열 데이터 대입 테스트
print("--- 🚨 가상 시계열 데이터(3 프레임 연속) 판단 테스트 ---")
# 상황: 처음엔 멀쩡하다가 점점 눈이 감기고(EAR 하락), 고개가 돌아가는(Yaw 상승) 흐름
dummy_sequence = np.array([
    [0.35, 1.0],  # 0.1초 전: 멀쩡함 (눈 뜸, 정면)
    [0.28, 1.2],  # 0.2초 전: 조금 이상함 (눈 반쯤 감김, 고개 돌아가기 시작)
    [0.20, 1.6]   # 현재: 딴짓 확정 (눈 감음, 고개 완전 돌아감)
])

# 정규화 및 텐서 변환
dummy_scaled = scaler.transform(dummy_sequence)
dummy_tensor = torch.FloatTensor(dummy_scaled).unsqueeze(0) # 배치 차원(1) 추가

model.eval()
with torch.no_grad():
    out = model(dummy_tensor)
    _, pred_risk = torch.max(out.data, 1)
    pred_val = pred_risk.item()

risk_map = {0: "안전 (Low) 🟢", 1: "주의 (Medium) 🟡", 2: "위험 (High) 🔴 (긴급 제동!)"}
print(f"입력된 0.3초간의 운전자 변화 흐름을 분석한 결과...")
print(f"👉 딥러닝(LSTM) 최종 판단: {risk_map[pred_val]}")
print("------------------------------------------------")