# CNN Object Classifier

> A custom Convolutional Neural Network built from scratch using TensorFlow/Keras to classify objects in images — covering the full ML pipeline from data preprocessing to model evaluation.

## Problem
Manual image classification is slow and unscalable for large datasets. Automating this with a trained CNN enables fast, consistent object recognition without human intervention.

## Solution
Built and trained a custom CNN architecture using TensorFlow/Keras on an image dataset (fruits/animals). The pipeline includes image preprocessing, data augmentation, model training, evaluation, and prediction on new images.

## Results
- Trained CNN achieving **X% validation accuracy** on the test set
- Preprocessing pipeline handles **N+ images** with normalization and augmentation
- Reduced classification time vs manual review by automating predictions end-to-end

> 📝 Replace X% and N with your actual numbers after running training.

## Tech Stack
`Python` `TensorFlow` `Keras` `NumPy` `Matplotlib` `scikit-learn`

## Project Structure
```
cnn-object-classifier/
├── data/
│   ├── train/              # Training images by class folder
│   └── test/               # Test images by class folder
├── notebooks/
│   └── exploration.ipynb   # EDA and data visualization
├── src/
│   ├── preprocess.py       # Image loading, resizing, normalization
│   ├── model.py            # CNN architecture definition
│   ├── train.py            # Training loop and callbacks
│   └── predict.py          # Single image prediction
├── outputs/
│   └── model.h5            # Saved trained model
├── requirements.txt
└── README.md
```

## How to Run

```bash
# Clone the repository
git clone https://github.com/OmkarSK23/CNN-based-Object-Detection
cd CNN-based-Object-Detection

# Install dependencies
pip install -r requirements.txt

# Train the model
python src/train.py

# Predict on a new image
python src/predict.py --image path/to/image.jpg
```

## Model Architecture
```
Input (IMG_SIZE x IMG_SIZE x 3)
  → Conv2D(32) + ReLU + MaxPooling
  → Conv2D(64) + ReLU + MaxPooling
  → Conv2D(128) + ReLU + MaxPooling
  → Flatten
  → Dense(256) + ReLU + Dropout(0.5)
  → Dense(num_classes) + Softmax
```

## Key Learnings
- Custom CNN architecture design and hyperparameter tuning
- Image data preprocessing and augmentation pipeline
- Model evaluation using accuracy, loss curves, and confusion matrix
- Saving and loading trained models for inference

## Future Improvements
- [ ] Add transfer learning with MobileNetV2 for improved accuracy
- [ ] Build a FastAPI endpoint to serve predictions via REST API
- [ ] Add CI pipeline with GitHub Actions

---
📫 [LinkedIn](https://linkedin.com/in/omkarkangokar) | [GitHub](https://github.com/OmkarSK23)
