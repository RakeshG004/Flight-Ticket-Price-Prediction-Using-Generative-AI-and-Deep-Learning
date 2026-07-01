import matplotlib.pyplot as plt

# Sample evaluation metrics (replace with your actual values)
models = ['LSTM', 'GAN', 'Linear Regression']
mae_scores = [450.0, 480.0, 720.0]  # Example MAE values

colors = ['#4CAF50', '#FF9800', '#2196F3']  # Green, Orange, Blue

plt.figure(figsize=(8, 5))
bars = plt.bar(models, mae_scores, color=colors, width=0.5)

# Add value labels on top of bars
for bar in bars:
    height = bar.get_height()
    plt.annotate(f'{height:.1f}',
                 xy=(bar.get_x() + bar.get_width() / 2, height),
                 xytext=(0, 5),  # offset text slightly above the bar
                 textcoords="offset points",
                 ha='center', va='bottom', fontsize=11)

plt.title('Model Comparison: Mean Absolute Error (MAE)', fontsize=14)
plt.ylabel('MAE (INR)')
plt.xlabel('Model')
plt.ylim(0, max(mae_scores) + 200)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('model_comparison_mae.png')
plt.show()
