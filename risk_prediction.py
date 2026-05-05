# 🧠 AI 위험도 예측 모델 (머신러닝 기초)
# 우리가 방금 만든 CSV 엑셀 데이터를 AI에게 먹여서 패턴을 학습시키고, 스스로 위험도를 예측하게 합니다.

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore') # 성가신 경고창 숨기기

print("⏳ 1. 추출된 데이터를 불러오고 AI를 세팅합니다...")

# 1. 방금 추출한 데이터 불러오기
try:
    df = pd.read_csv('driver_log.csv')
except FileNotFoundError:
    print("❌ 'driver_log.csv' 파일이 없습니다. 먼저 데이터 추출 코드를 실행해주세요!")
    exit()

# 2. AI에게 정답(위험도 등급)을 알려주기 위한 임시 라벨링 작업
# 실제 연구에선 사람이 직접 상황을 보고 정답을 매기지만, 오늘은 규칙을 만들어 정답지를 자동 생성합니다.
def assign_risk(row):
    if "Closed" in row['Eye_Status']:
        return 2 # High (위험 - 눈 감음)
    elif "Looking" in row['Head_Status']:
        return 1 # Medium (주의 - 딴짓)
    else:
        return 0 # Low (안전 - 정면 주시)

df['Risk_Level'] = df.apply(assign_risk, axis=1)

# 3. AI가 학습할 문제(X)와 정답(y) 분리
# X: AI가 보고 판단할 힌트 (눈 깜박임 수치, 고개 각도 수치)
X = df[['EAR_Value', 'Yaw_Ratio']]
# y: AI가 맞춰야 할 정답 (위험도 등급)
y = df['Risk_Level']

# 전체 데이터 중 80%는 AI를 가르치는 데(학습) 쓰고, 20%는 AI를 시험 보는 데(테스트) 씁니다.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("🤖 2. AI가 운전자의 행동 패턴(숫자)을 열심히 학습하고 있습니다...")
# 머신러닝 알고리즘 중 가장 성능이 좋은 '랜덤 포레스트(Random Forest)' 사용
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 4. 학습된 AI 모델 시험 보기 (정확도 테스트)
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"\n🎉 AI 학습 완료! 👉 예측 정확도: {accuracy * 100:.2f}%\n")

# 5. 가상의 실시간 데이터로 AI 성능 테스트해보기
print("--- 🚨 가상 실시간 데이터 AI 위험도 판단 테스트 ---")

# 상황 1: EAR=0.2 (수치가 낮음=눈 감음), Yaw=1.0 (정면)
test_data1 = pd.DataFrame({'EAR_Value': [0.20], 'Yaw_Ratio': [1.0]})
# 상황 2: EAR=0.35 (수치 높음=눈 뜸), Yaw=1.6 (비율 높음=딴짓)
test_data2 = pd.DataFrame({'EAR_Value': [0.35], 'Yaw_Ratio': [1.6]})

# AI에게 예측시켜보기
pred1 = model.predict(test_data1)[0]
pred2 = model.predict(test_data2)[0]

risk_map = {0: "안전 (Low) 🟢", 1: "주의 (Medium) 🟡", 2: "위험 (High) 🔴 (긴급 제동!)"}

print(f"상황 1 (눈을 감은 수치 입력) -> AI 판단: {risk_map[pred1]}")
print(f"상황 2 (고개를 돌린 수치 입력) -> AI 판단: {risk_map[pred2]}")
print("------------------------------------------------")