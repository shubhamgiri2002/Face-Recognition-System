# Face Recognition Attendance System

A simple face-recognition attendance project that:

1. Captures registered students' or employees' face images from an IP camera.
2. Converts the images into training data.
3. Trains a small Convolutional Neural Network (CNN).
4. Recognizes a person from a live camera stream.
5. Can be connected to attendance logging, such as a CSV file or database.

The project uses OpenCV for face detection and image processing, and Keras for model training and prediction. The current repository performs face recognition but does **not yet save attendance records**.

## Workflow

```mermaid
flowchart LR
    A[Student or employee<br/>stands in front of camera] --> B[IP camera<br/>MJPEG stream]
    B --> C[recognize.py]
    C --> D[Face detection<br/>Haar Cascade]
    D --> E[Preprocess face<br/>100 x 100 grayscale]
    E --> F[Load final_model.h5]
    F --> G[Predict person name]
    G --> H[Display recognized name]
    H --> I{Attendance logging}
    I -->|Not implemented yet| J[Add CSV/database<br/>logging here]

    K[Register a person] --> L[collect_data.py]
    L --> M[Capture 100 face images]
    M --> N[consolidated_data.py]
    N --> O[Create images.p<br/>and labels.p]
    O --> P[Face_Detection.ipynb]
    P --> Q[Train CNN]
    Q --> F
```

## Project Files

| File | Purpose |
|---|---|
| `collect_data.py` | Captures 100 face samples for one person from an IP camera stream. |
| `consolidated_data.py` | Reads the saved images, creates labels from filenames, and writes `clean data/images.p` and `clean data/labels.p`. |
| `Face_Detection.ipynb` | Loads the prepared data, trains a CNN, and saves `final_model.h5`. |
| `recognize.py` | Reads the live camera stream, detects faces, predicts names, and displays the result. This is the attendance recognition step. |
| `haarcascade_frontalface_default.xml` | Haar Cascade model used by OpenCV to locate faces. |
| `final_model.h5` | Pre-trained Keras model included with the project. |
| `clean data/images.p` | Pickled NumPy array of prepared face images. |
| `clean data/labels.p` | Pickled NumPy array of person labels. |

## Requirements

- Python 3.10 or newer
- An IP camera or phone camera application that provides an MJPEG stream
- A working camera stream URL such as `http://<camera-ip>:8080/shot.jpg`
- The following Python packages:

```text
opencv-python
numpy
keras
tensorflow
matplotlib
scikit-learn
```

Install the packages:

```bash
pip install opencv-python numpy keras tensorflow matplotlib scikit-learn
```

> `tensorflow` provides the backend used by Keras. Use a TensorFlow version compatible with your Python version.

## Setup

1. Clone or download this project.
2. Open a terminal in the project folder.
3. Install the packages shown above.
4. Make sure your camera stream is reachable from the computer.
5. Update the camera URL and file paths in the scripts as described below.

## How to Use the Attendance System

### Step 1: Collect face images

Create an `Images` folder in the project directory, then run:

```bash
python collect_data.py
```

The script:

- Opens the configured IP camera stream.
- Detects faces with the Haar Cascade.
- Captures 100 face samples.
- Asks for the person's name.
- Saves images as `Images/<name>_<number>.jpg`.

Press `q` to stop the capture window.

### Step 2: Prepare the training data

Run:

```bash
python consolidated_data.py
```

This script:

- Reads every image from `Images`.
- Resizes each image to `100 x 100`.
- Converts it to grayscale.
- Uses the text before `_` in the filename as the label.
- Saves the arrays to `clean data/images.p` and `clean data/labels.p`.

> Current note: `consolidated_data.py` has a missing closing parenthesis in the `cv2.resize(...)` line. Add the missing `)` before running it:
>
> ```python
> image = cv2.resize(image, (100, 100))
> ```

### Step 3: Train the model

Open `Face_Detection.ipynb` in Jupyter Notebook, JupyterLab, VS Code, or Google Colab.

The notebook:

- Loads `images.p` and `labels.p`.
- Encodes person names as numbers.
- Applies histogram equalization and normalizes pixels to the range `0` to `1`.
- Builds a CNN with convolution, pooling, flatten, and dense layers.
- Trains the model for 10 epochs.
- Saves the trained model as `final_model.h5`.

If you use Colab, upload `images.p` and `labels.p` to `/content` and update the notebook paths if necessary.

### Step 4: Run live attendance recognition

Run:

```bash
python recognize.py
```

The script detects faces in the camera stream, passes each face to the trained model, and shows the predicted name on the video frame. Press `q` to close it.

In an attendance system, this recognized name can be used to mark attendance. The current script only displays the name; it does not write an attendance record.

## Configuration You Must Update

The scripts currently contain absolute Windows paths and camera addresses from the original developer's computer. Update them before running:

### `collect_data.py`

```python
classifier = cv2.CascadeClassifier(
    r"C:/Users/shubh/OneDrive/Desktop/FACE DETECTION/FACE DETECTION/haarcascade_frontalface_default.xml"
)
url = "http://192.0.0.2:8080/shot.jpg"
```

Change the classifier path to the local Haar Cascade file and change `url` to your camera stream URL.

### `recognize.py`

```python
classifier = cv2.CascadeClassifier(
    r"C:/Users/shubh/OneDrive/Desktop/FACE DETECTION/FACE DETECTION/haarcascade_frontalface_default.xml"
)
model = load_model(
    "C:/Users/shubh/OneDrive/Desktop/FACE DETECTION/FACE DETECTION/final_model.h5"
)
URL = "http://192.168.143.205:8080/shot.jpg"
```

Change these values to your local `haarcascade_frontalface_default.xml`, `final_model.h5`, and camera stream URL.

### Label mapping in `recognize.py`

The recognition script currently has this label list:

```python
labels = ['Arun', 'Shubham', 'Shubham']
```

It must match the class order learned by your trained model. For a model trained on `Rishi` and `Tasha`, for example, the list should be:

```python
labels = ['Rishi', 'Tasha']
```

If you add more people, update the list and retrain the model.

## Attendance Workflow Summary

```text
Registration:
    camera -> collect face images -> Images/<person>_<sample>.jpg
    -> clean data/images.p + clean data/labels.p
    -> train CNN -> final_model.h5

Attendance recognition:
    camera -> detect face -> preprocess face
    -> predict person -> display recognized name
    -> add attendance entry (not implemented in the current scripts)
```

## Troubleshooting

- **Camera stream does not open:** Verify the camera URL in a browser and make sure the phone/computer and camera are on the same network.
- **No faces are detected:** Improve lighting, move closer to the camera, or adjust `detectMultiScale` parameters.
- **`Images` folder not found:** Create the folder before running `collect_data.py`.
- **`haarcascade...xml` not found:** Update the classifier path to the local XML file.
- **Model or label mismatch:** Ensure `recognize.py` label names and order match the classes used when training.
- **Keras cannot load `final_model.h5`:** Install a compatible TensorFlow/Keras version and try reopening the model in the same major Keras version used for training.
- **Poor recognition:** Collect more varied samples with different angles, expressions, and lighting, then retrain.
- **Attendance is not being saved:** The current project does not include attendance logging. Add CSV or database logic to `recognize.py` after a name is recognized.
- **Duplicate attendance entries:** If you add attendance logging, store the date and time and prevent the same person from being recorded twice for the same attendance period.

## Notes

- This project is intended for learning and small local attendance demonstrations.
- The current model and label mapping may not match every person in your environment.
- The current scripts recognize faces but do not create attendance records.
- The system does not provide identity verification or security guarantees.
- Face data should be collected and stored with the consent of the people involved.
