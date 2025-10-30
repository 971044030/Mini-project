"""
Four Quadrant Comparison Chart: Comparing different models in semantic classification
Performance vs Resource Consumption
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
import matplotlib.patches as mpatches

# Set font for better display
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# Define model data and positions
# X-axis: Resource Consumption (0-100, higher means more consumption)
# Y-axis: Performance (0-100, higher means better performance)

models = {
    'Bag of Words': {
        'x': 15,  # Low resource consumption
        'y': 45,  # Medium performance
        'color': '#FF6B6B',
        'marker': 'o',
        'size': 300
    },
    'TF-IDF': {
        'x': 20,  # Low resource consumption (slightly higher than BoW)
        'y': 55,  # Medium performance (slightly better than BoW)
        'color': '#4ECDC4',
        'marker': 's',
        'size': 300
    },
    'Word Embeddings': {
        'x': 40,  # Medium resource consumption
        'y': 70,  # Good performance
        'color': '#95E1D3',
        'marker': '^',
        'size': 300
    },
    'Transformer': {
        'x': 85,  # High resource consumption
        'y': 92,  # High performance
        'color': '#F38181',
        'marker': 'D',
        'size': 350
    }
}

# Create the plot
fig, ax = plt.subplots(figsize=(12, 10))

# Draw quadrant dividing lines
ax.axhline(y=50, color='gray', linestyle='--', linewidth=1, alpha=0.5)
ax.axvline(x=50, color='gray', linestyle='--', linewidth=1, alpha=0.5)

# Add quadrant labels
ax.text(25, 75, 'Low Consumption\nHigh Performance', fontsize=12, ha='center', va='center',
        bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.3))
ax.text(75, 75, 'High Consumption\nHigh Performance', fontsize=12, ha='center', va='center',
        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
ax.text(25, 25, 'Low Consumption\nLow Performance', fontsize=12, ha='center', va='center',
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.3))
ax.text(75, 25, 'High Consumption\nLow Performance', fontsize=12, ha='center', va='center',
        bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.3))

# Plot each model
for model_name, model_data in models.items():
    ax.scatter(model_data['x'], model_data['y'], 
               s=model_data['size'], 
               c=model_data['color'], 
               marker=model_data['marker'],
               edgecolors='black', 
               linewidths=2,
               alpha=0.8,
               zorder=5)
    
    # Add model labels
    # Adjust label positions to avoid overlap
    if model_name == 'Transformer\n(BERT, etc.)':
        ax.annotate(model_name, 
                   xy=(model_data['x'], model_data['y']),
                   xytext=(model_data['x'] + 8, model_data['y'] + 5),
                   fontsize=11,
                   fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8, edgecolor='black'),
                   arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0.3', color='black', lw=1.5))
    elif model_name == 'Word Embeddings':
        ax.annotate(model_name, 
                   xy=(model_data['x'], model_data['y']),
                   xytext=(model_data['x'] - 5, model_data['y'] + 6),
                   fontsize=11,
                   fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8, edgecolor='black'),
                   arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=-0.3', color='black', lw=1.5))
    elif model_name == 'TF-IDF':
        ax.annotate(model_name, 
                   xy=(model_data['x'], model_data['y']),
                   xytext=(model_data['x'] + 5, model_data['y'] - 8),
                   fontsize=11,
                   fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8, edgecolor='black'),
                   arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0.3', color='black', lw=1.5))
    else:  # Bag of Words
        ax.annotate(model_name, 
                   xy=(model_data['x'], model_data['y']),
                   xytext=(model_data['x'] - 5, model_data['y'] - 8),
                   fontsize=11,
                   fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8, edgecolor='black'),
                   arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=-0.2', color='black', lw=1.5))

# Set axes
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.set_xlabel('Resource Consumption', fontsize=14, fontweight='bold')
ax.set_ylabel('Performance', fontsize=14, fontweight='bold')
ax.set_title('Four Quadrant Model Comparison\n(Performance vs Resource Consumption)', fontsize=16, fontweight='bold', pad=20)

# Hide axis ticks and labels
ax.set_xticks([])
ax.set_yticks([])

# Add axis descriptions
# ax.text(50, -5, 'Low ← Resource Consumption → High', fontsize=10, ha='center', style='italic')
# ax.text(-8, 50, 'Low\n↓\nPerformance\n↑\nHigh', fontsize=10, va='center', ha='center', style='italic')

# Add legend
legend_elements = []
for model_name, model_data in models.items():
    legend_elements.append(
        plt.Line2D([0], [0], 
                  marker=model_data['marker'], 
                  color='w', 
                  markerfacecolor=model_data['color'],
                  markersize=12,
                  markeredgecolor='black',
                  markeredgewidth=1.5,
                  label=model_name.replace('\n', ' '))
    )

ax.legend(handles=legend_elements, loc='upper left', fontsize=10, framealpha=0.9, 
          handletextpad=0.5, columnspacing=1.0, labelspacing=1.2)

# Add grid
ax.grid(True, alpha=0.15, linestyle='-', linewidth=0.3)

# Adjust layout
plt.tight_layout()

# Save the plot
output_path = '/home/xingpeng001/6483_miniproject/bert_sentiment_analysis/results/model_comparison_quadrant_en.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"Chart saved to: {output_path}")

# Show the plot
plt.show()

# Print model comparison summary
print("\n=== Model Comparison Summary ===")
print("Resource Consumption Ranking (Low to High):")
resource_order = sorted(models.items(), key=lambda x: x[1]['x'])
for i, (name, data) in enumerate(resource_order, 1):
    print(f"{i}. {name.replace(chr(10), ' ')}: {data['x']}/100")

print("\nPerformance Ranking (Low to High):")
performance_order = sorted(models.items(), key=lambda x: x[1]['y'])
for i, (name, data) in enumerate(performance_order, 1):
    print(f"{i}. {name.replace(chr(10), ' ')}: {data['y']}/100")

print("\n=== Detailed Analysis ===")
print("1. Bag of Words (BoW):")
print("   - Lowest resource consumption (15/100)")
print("   - Basic performance (45/100)")
print("   - Suitable for simple text classification tasks")
print("   - Fast training and inference")

print("\n2. TF-IDF:")
print("   - Low resource consumption (20/100)")
print("   - Moderate performance (55/100)")
print("   - Better than BoW due to term frequency weighting")
print("   - Good balance for many applications")

print("\n3. Word Embeddings (Word2Vec/GloVe):")
print("   - Medium resource consumption (40/100)")
print("   - Good performance (70/100)")
print("   - Captures semantic relationships between words")
print("   - Pre-trained embeddings available")

print("\n4. Transformer (BERT, etc.):")
print("   - Highest resource consumption (85/100)")
print("   - Best performance (92/100)")
print("   - State-of-the-art for most NLP tasks")
print("   - Requires significant computational resources")
