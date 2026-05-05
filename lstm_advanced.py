# 🧠 멀티모달 융합 LSTM 시계열 예측 모델 (논문 파이프라인 최종 단계)
# 운전자 상태와 도로 상황이 결합된 5개의 특징(Feature)을 바탕으로 최종 위험도를 학습합니다.

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

print("⏳ 1. 마스터 데이터셋을 불러옵니다...")

# 1. 방금 융합해서 만든 마스터 엑셀 파일 불러오기
try:
    df = pd.read_csv('final_master_dataset.csv')
    print("✅ 'final_master_dataset.csv' 불러오기 성공!")
except FileNotFoundError:
    print("❌ 파일이 없습니다. data_sync.py를 먼저 실행해주세요.")
    exit()

# 2. 🌟 논문의 핵심 로직: 융합 위험도 정답지(Label) 만들기 🌟
# (실제 논문에서는 이 룰 기반으로 AI에게 먼저 정답을 가르쳐줍니다.)
def create_label(row):
    # 조건 1: TTC가 2.5초 이하(충돌 임박)인데, 운전자가 딴짓(눈 감음 OR 고개 돌림 OR 반응 느림)을 하면 무조건 High!
    if row['TTC(sec)'] <= 2.5 and (row['EAR_Value'] < 0.25 or row['Yaw_Ratio'] > 1.5 or row['Reaction_Delay(sec)'] > 1.0):
        return 2 # High (긴급 제동)
    # 조건 2: 거리가 약간 좁혀지거나(TTC < 5.0) 가벼운 딴짓이 감지되면 Medium
    elif row['TTC(sec)'] <= 5.0 or (row['EAR_Value'] < 0.25 or row['Yaw_Ratio'] > 1.5):
        return 1 # Medium (시각/음성 경고)
    # 조건 3: 전방 주시 잘 하고 있고 차간 거리도 넉넉하면 Low
    else:
        return 0 # Low (안전)

df['Risk_Level'] = df.apply(create_label, axis=1)

# 3. 딥러닝을 위한 시계열 데이터(Sequence) 변환
seq_length = 3  # 과거 0.3초간의 흐름을 묶어서 봄
# 💡 핵심: 입력 변수(Feature)가 기존 2개에서 5개로 늘어났습니다!
features = df[['TTC(sec)', 'Speed(km/h)', 'EAR_Value', 'Yaw_Ratio', 'Reaction_Delay(sec)']].values
labels = df['Risk_Level'].values

# 숫자 크기가 제각각이므로 0~1 사이로 스케일링(정규화)
scaler = MinMaxScaler()
features_scaled = scaler.fit_transform(features)

X_seq, y_seq = [], []
for i in range(len(features_scaled) - seq_length):
    X_seq.append(features_scaled[i : i + seq_length])
    y_seq.append(labels[i + seq_length])

X_seq = np.array(X_seq)
y_seq = np.array(y_seq)

# 80%는 학습용, 20%는 시험용
X_train, X_test, y_train, y_test = train_test_split(X_seq, y_seq, test_size=0.2, random_state=42)

# PyTorch 텐서 변환
X_train_t = torch.FloatTensor(X_train)
y_train_t = torch.LongTensor(y_train)
X_test_t = torch.FloatTensor(X_test)
y_test_t = torch.LongTensor(y_test)

# 4. 🧠 다중 변수 LSTM 신경망 모델 설계
class AdvancedRiskLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(AdvancedRiskLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)
        
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        final_output = self.fc(lstm_out[:, -1, :]) # 가장 마지막 시점의 기억으로 판단
        return final_output

# 💡 input_size=5 로 변경됨 (TTC, 속도, 눈, 고개, 반응지연)
model = AdvancedRiskLSTM(input_size=5, hidden_size=32, num_classes=3)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# 5. 🏋️‍♂️ AI 모델 학습 시작
print("\n🤖 2. 통합 LSTM 딥러닝 모델이 5차원 융합 데이터 패턴을 학습합니다...")
epochs = 50
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train_t)
    loss = criterion(outputs, y_train_t)
    loss.backward()
    optimizer.step()
    
    if (epoch+1) % 10 == 0:
        print(f"   ▶ Epoch [{epoch+1}/{epochs}], 오차(Loss): {loss.item():.4f}")

# 6. 🎯 학습된 모델 성능 테스트
model.eval()
with torch.no_grad():
    test_outputs = model(X_test_t)
    _, predicted = torch.max(test_outputs.data, 1)
    accuracy = (predicted == y_test_t).sum().item() / len(y_test_t)

print(f"\n🎉 학습 완료! 👉 융합 LSTM 모델 최종 예측 정확도: {accuracy * 100:.2f}%\n")

# 7. 극단적 가상 상황 테스트
print("--- 🚨 극단적 융합 상황 AI 판단 테스트 ---")
# 상황: 앞차 급정거(TTC 1.0초) + 운전자 폰 보는 중(Yaw 1.8) + 속도 70km/h
extreme_scenario = np.array([
    [1.8, 68, 0.30, 1.2, 0.6], # 0.2초 전: 차가 가까워지고 고개가 돌아가기 시작
    [1.4, 69, 0.28, 1.5, 0.9], # 0.1초 전: 위험 임박, 시선 완전 이탈
    [1.0, 70, 0.20, 1.8, 1.2]  # 현재: 충돌 1초 전, 눈감고 폰보는 중 (최악의 상황)
])

scenario_scaled = scaler.transform(extreme_scenario)
scenario_tensor = torch.FloatTensor(scenario_scaled).unsqueeze(0)

model.eval()
with torch.no_grad():
    out = model(scenario_tensor)
    # Softmax 확률 도출
    probs = torch.nn.functional.softmax(out, dim=1).numpy()[0]
    _, pred_risk = torch.max(out.data, 1)

risk_map = {0: "안전 (Low) 🟢", 1: "주의 (Medium) 🟡", 2: "위험 (High) 🔴 (긴급 제동 및 진동 알람!)"}
print(f"입력 벡터(마지막 프레임): [TTC:1.0초, 속도:70, EAR:0.2(졸음), Yaw:1.8(딴짓), 지연:1.2초]")
print(f"📊 AI 확률 분석: Low {probs[0]*100:.1f}% | Mid {probs[1]*100:.1f}% | High {probs[2]*100:.1f}%")
print(f"👉 최종 AI 판단 명령: {risk_map[pred_risk.item()]}")
print("-" * 60)