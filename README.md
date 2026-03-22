# Push-Up Pose Estimation & Form Analysis

This project is an automated computer vision and deep learning system designed to assess push-up workout form. It analyzes workout videos to classify the exercise execution as a "Correct sequence" or "Wrong sequence" by capturing and evaluating the user's pose throughout the movement.

## Features
- **Dataset Integration**: Automatically downloads the push-up dataset directly from Kaggle.
- **Pose Extraction & Normalization**: Utilizes **OpenCV** and **MediaPipe** to extract 33 3D posture landmarks from each video frame, mapping out body geometry.
- **Data Standardization**: Normalizes spatial landmark coordinates and uniformly samples video sequences to a fixed number of frames (100 frames) to handle varying video lengths.
- **Deep Learning Classification**: Employs an **LSTM** (Long Short-Term Memory) neural network built with **TensorFlow/Keras** for accurate time-series classification.
- **Evaluation & Visualizations**: Includes training/validation loss and accuracy plots, as well as confusion matrices using **Scikit-learn**, **Matplotlib**, and **Seaborn**.

## Technologies Used
- **Python 3.x**
- **MediaPipe** (Pose Estimation)
- **OpenCV** (Video Processing)
- **TensorFlow / Keras** (LSTM Model)
- **Scikit-Learn** (Data Splitting & Evaluation)
- **NumPy & Pandas** (Data Manipulation)
- **Matplotlib & Seaborn** (Data Visualization)



### Execution Flow:
1. **Data Collection:** Downloads the dataset from Kaggle (`mohamadashrafsalama/pushup`).
2. **Preprocessing:** Reads the videos, extracts MediaPipe pose landmarks, normalizes them, and uniformly samples 100 frames per video.
3. **Training:** Trains the sequential LSTM model and saves the best weights to `best_video_lstm.h5`.
4. **Evaluation:** Outputs the classification report and confusion matrix on the validation and test splits.
5. **Inference:** Tests a sample video against the trained model to predict whether the sequence is correct or wrong.

