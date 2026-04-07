"""
Interactive Emotion Prediction — Enter an image path to classify the emotion.
Uses the trained model saved by affectnet_fer_classification.ipynb
"""
import os
import numpy as np
import joblib
from PIL import Image
import matplotlib.pyplot as plt

# ── Configuration ──
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "results", "emotion_model.pkl")

EMOTION_COLORS = {
    'anger': '#E74C3C', 'contempt': '#9B59B6', 'disgust': '#27AE60',
    'fear': '#F39C12',  'happy': '#F1C40F',    'neutral': '#95A5A6',
    'sad': '#3498DB',   'surprise': '#E67E22'
}

def load_model():
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model not found at '{MODEL_PATH}'")
        print("Please run the notebook first to train and save the model.")
        return None
    data = joblib.load(MODEL_PATH)
    print(f"Model loaded: {data.get('model_name', 'Unknown')}")
    print(f"Classes: {list(data['le'].classes_)}")
    return data

def predict_emotion(image_path, model_data):
    clf    = model_data['model']
    le     = model_data['le']
    pca    = model_data['pca']
    scaler = model_data['scaler']

    try:
        img = Image.open(image_path)
    except FileNotFoundError:
        print(f"  File not found: '{image_path}'")
        return
    except Exception as e:
        print(f"  Error opening image: {e}")
        return

    img_rgb = img.convert('RGB')
    gray    = img.convert('L').resize((48, 48))
    flat    = np.array(gray, dtype=np.float32).flatten() / 255.0

    X = scaler.transform(flat.reshape(1, -1))
    X = pca.transform(X)

    pred_idx = clf.predict(X)[0]
    emotion  = le.inverse_transform([pred_idx])[0]

    # Probabilities
    try:
        proba = clf.predict_proba(X)[0]
        has_proba = True
    except AttributeError:
        has_proba = False

    # ── Visualization ──
    if has_proba:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5),
                                        gridspec_kw={'width_ratios': [1, 1.4]})
    else:
        fig, ax1 = plt.subplots(figsize=(6, 5))

    ax1.imshow(np.array(img_rgb))
    ax1.set_title(f'Predicted: {emotion.upper()}', fontsize=16, fontweight='bold',
                  color=EMOTION_COLORS.get(emotion, '#333'))
    ax1.axis('off')

    if has_proba:
        order  = np.argsort(proba)[::-1]
        labels = [le.inverse_transform([i])[0] for i in order]
        pcts   = proba[order] * 100
        colors = [EMOTION_COLORS.get(l, '#888') for l in labels]

        bars = ax2.barh(range(len(labels)), pcts, color=colors,
                        edgecolor='white', linewidth=0.8)
        ax2.set_yticks(range(len(labels)))
        ax2.set_yticklabels([l.capitalize() for l in labels], fontsize=12)
        ax2.set_xlabel('Confidence (%)', fontsize=12)
        ax2.set_title('Prediction Confidence', fontsize=14, fontweight='bold')
        ax2.set_xlim(0, 105)
        ax2.invert_yaxis()
        for bar, pct in zip(bars, pcts):
            ax2.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                     f'{pct:.1f}%', va='center', fontweight='bold', fontsize=10)

    plt.tight_layout()
    plt.show()

    # Text summary
    print(f"\n  Predicted Emotion: {emotion.upper()}", end="")
    if has_proba:
        print(f"  |  Confidence: {proba[pred_idx]*100:.2f}%")
        for i in order:
            l = le.inverse_transform([i])[0]
            print(f"    {l:<12} {proba[i]*100:>6.2f}%")
    else:
        print()


# ── Main Loop ──
if __name__ == "__main__":
    model_data = load_model()
    if model_data is None:
        exit(1)

    print("\n--- Interactive Emotion Predictor ---")
    print("Type the full path to a face image, or 'quit' to exit.\n")

    while True:
        user_input = input("Image path: ").strip().strip('"').strip("'")
        if user_input.lower() in ('quit', 'exit', 'q', ''):
            print("Goodbye!")
            break
        predict_emotion(user_input, model_data)
        print()
