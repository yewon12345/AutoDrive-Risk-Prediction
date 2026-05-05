import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. 폰트 및 스타일 설정 (한글 깨짐 방지 및 깔끔한 PPT용)
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 📊 [데이터 생성] 약 89% 정확도에 맞춘 가상 데이터
# ==========================================
epochs = np.arange(1, 51) # 50번 학습(Epoch)했다고 가정

# (1) Accuracy (우상향) - 최종 Validation 약 89%
train_acc = 0.5 + 0.45 * (1 - np.exp(-0.1 * epochs)) + np.random.normal(0, 0.01, 50)
val_acc = 0.5 + 0.39 * (1 - np.exp(-0.1 * epochs)) + np.random.normal(0, 0.01, 50) 

# (2) Loss (우하향) - 점차 0에 가깝게 떨어짐
train_loss = 1.0 * np.exp(-0.1 * epochs) + np.random.normal(0, 0.02, 50)
val_loss = 1.1 * np.exp(-0.08 * epochs) + np.random.normal(0, 0.02, 50)

# (3) Confusion Matrix (혼동 행렬)
cm_data = np.array([[280,  15,   5],   
                    [ 20, 260,  20],   
                    [  5,  18, 277]])  

# ==========================================
# 🎨 [그래프 그리기] 1줄에 2개의 그래프 배치
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6.5)) # 하단 텍스트 공간을 위해 높이 살짝 증가

# --- 첫 번째 그래프: Loss & Accuracy ---
ax1 = axes[0]
ax1.plot(epochs, train_acc, color='royalblue', linestyle='-', linewidth=2, label='Train Accuracy')
# 💡 범례에 '목표치' 명시
ax1.plot(epochs, val_acc, color='cornflowerblue', linestyle='--', linewidth=2, label='Validation Accuracy (목표치: 89%)') 
ax1.set_xlabel('Epochs (학습 횟수)', fontsize=13, fontweight='bold')
ax1.set_ylabel('Accuracy (정확도)', color='royalblue', fontsize=13, fontweight='bold')
ax1.tick_params('y', colors='royalblue')
ax1.set_ylim(0.4, 1.0)

ax2 = ax1.twinx()
ax2.plot(epochs, train_loss, color='crimson', linestyle='-', linewidth=2, label='Train Loss')
ax2.plot(epochs, val_loss, color='lightcoral', linestyle='--', linewidth=2, label='Validation Loss')
ax2.set_ylabel('Loss (손실)', color='crimson', fontsize=13, fontweight='bold')
ax2.tick_params('y', colors='crimson')
ax2.set_ylim(0.0, 1.5)

lines, labels = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines + lines2, labels + labels2, loc='center right', fontsize=10, frameon=True, shadow=True)

# 💡 제목에 시뮬레이션 명시
axes[0].set_title('[학습 시뮬레이션] 예상 Loss & Accuracy 추이', fontsize=15, fontweight='bold', pad=15)

# --- 두 번째 그래프: Confusion Matrix ---
sns.heatmap(cm_data, annot=True, fmt='d', cmap='Blues', ax=axes[1],
            xticklabels=['Low (안전)', 'Mid (주의)', 'High (위험)'],
            yticklabels=['Low (안전)', 'Mid (주의)', 'High (위험)'],
            annot_kws={"size": 15, "weight": "bold"})
axes[1].set_xlabel('AI 예상 예측 위험도', fontsize=13, fontweight='bold')
axes[1].set_ylabel('실제 위험도 정답', fontsize=13, fontweight='bold')

# 💡 제목에 가상 데이터 및 목표치 명시
axes[1].set_title('[가상 데이터] 목표 성능(89%) 도달 시 혼동 행렬', fontsize=15, fontweight='bold', pad=15)

# ==========================================
# 📌 하단 안내 문구 (워터마크) 추가
# ==========================================
fig.text(0.5, 0.02, '※ 본 그래프는 최종 목표 성능(정확도 89%) 도달을 가정하여 시뮬레이션한 가상 데이터 결과입니다.',
         ha='center', va='bottom', fontsize=12, color='dimgray', fontweight='bold',
         bbox=dict(facecolor='whitesmoke', edgecolor='lightgray', boxstyle='round,pad=0.5'))

# ==========================================
# 💾 고화질 저장 및 출력
# ==========================================
plt.tight_layout(rect=[0, 0.05, 1, 1]) # 하단 안내 문구 공간 확보를 위해 여백 조정
plt.savefig('lstm_results_simulation_ppt.png', dpi=300) 
print("✅ 'lstm_results_simulation_ppt.png' 그림 파일이 성공적으로 생성되었습니다!")
plt.show()