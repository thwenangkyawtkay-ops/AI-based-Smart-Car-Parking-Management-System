# Myanmar Smart Car Parking Management System

An AI-based Smart Car Parking Management System developed using Python, PySide6, YOLO26s-Seg, YOLO License Plate Detection, and FastPlateOCR.

This project aims to make parking management more efficient through automated parking-space monitoring, vehicle entry and exit processing, license plate recognition, parking fee calculation, and payment record management.

The system supports both **Local Desktop Inference** and **Kaggle Cloud GPU Inference**, allowing users to choose an approach based on their computer hardware.

---

## 1. Project Overview

The system combines computer vision, deep learning, and a desktop application to support smart parking operations.

It uses two main AI processes:

- **Parking-Space Detection:** YOLO26s-Seg performs instance segmentation to identify empty and occupied parking spaces.
- **License Plate Recognition:** A YOLO-based detector locates vehicle license plates, and FastPlateOCR recognizes the characters on the detected plates.

The desktop application provides an interface for monitoring parking conditions and managing vehicle parking records.

## 2. Main Features

### 2.1 Parking-Space Management

- Detects empty and occupied parking spaces using YOLO26s-Seg.
- Uses instance segmentation to identify the shape and location of parking spaces.
- Applies **ROI (Region of Interest)** to define and focus on selected parking areas for occupancy monitoring.
- Displays parking occupancy through a visual parking map.
- Uses different colors to represent empty and occupied spaces.
- Shows the total number of empty and occupied parking spaces.
- Maintains parking-space IDs during monitoring.

### 2.2 Vehicle Entry and Exit Management

- Processes vehicle entry and exit videos.
- Detects license plate regions using a YOLO-based license plate detector.
- Recognizes license plate characters using FastPlateOCR.
- Records vehicle entry and exit information.
- Checks parking availability before allowing vehicle entry.
- Displays entry and exit camera views in the desktop application.

### 2.3 Parking Fee and Payment Management

- Calculates parking duration.
- Calculates parking fees based on the configured pricing rules.
- Tracks payment status (PAID / UNPAID).
- Supports different payment methods.
- Generates parking receipts.
- Supports event discounts where configured.

### 2.4 Parking History

- Stores parking records using an SQLite database.
- Displays vehicle plate numbers and parking information.
- Stores available vehicle entry and exit images.
- Records entry time, exit time, parking duration, fees, and payment information.

### 2.5 Desktop Application

- Developed using PySide6.
- Provides Dashboard, Camera View, Payment, Controls & Inference, and About pages.
- Supports Local Desktop Mode and Kaggle Cloud GPU Mode.
- Provides an interface for selecting videos and controlling inference operations.

## 3. AI Models and Their Roles

| Model / Technology | Purpose |
|---|---|
| YOLO26s-Seg | Parking-space instance segmentation |
| YOLO License Plate Detector | Detects and locates license plates |
| FastPlateOCR | Recognizes characters from detected license plates |

### Model Files

- `best.pt` – trained YOLO26s-Seg parking-space model.
- `plate_best.pt` – trained YOLO license plate detection model.

FastPlateOCR uses its own OCR model and configuration files.

The trained model weights are separate from the source code. Users must provide the required model files for inference.

## 4. Local Desktop and Cloud GPU Inference

The application provides two inference modes.

### 4.1 Local Desktop Mode

Local Desktop Mode performs AI inference directly on the user's own computer.

**Requirements:**
- Windows desktop computer.
- Python and the required Python libraries.
- Trained model files (`best.pt` and `plate_best.pt`).
- A compatible NVIDIA GPU is recommended for faster inference.

Users can place the trained model files in the configured local model directory and run the application directly.

A suitable local GPU is recommended, but CPU inference may also be possible depending on the computer's hardware. Processing on a CPU can be significantly slower.

**Kaggle is not required for Local Desktop Mode.** Users with suitable local hardware can run the application without connecting to a cloud GPU service.

### 4.2 Kaggle Cloud GPU Mode

Cloud Mode provides an alternative for users whose computers have limited hardware resources or do not have a suitable GPU.

Instead of running AI inference locally, the desktop application sends the selected video to Kaggle for processing using an available GPU accelerator.

**Requirements:**
- A Kaggle account.
- Kaggle API credentials configured on the computer.
- An available Kaggle GPU accelerator.
- Internet connection.
- A Kaggle Dataset containing the required trained model files.
- The project's Kaggle notebook configuration.

**Cloud inference workflow:**

1. Create a Kaggle account.
2. Configure Kaggle API credentials on the desktop computer.
3. Upload the trained model files to a Kaggle Dataset.
4. Configure the Kaggle notebook and enable an available GPU accelerator.
5. Select Cloud Mode in the desktop application.
6. Select the video for processing.
7. The desktop application sends the video to Kaggle.
8. Kaggle processes the video using the AI models.
9. The processed results are retrieved and displayed in the desktop application.

### 4.3 Automatic Dependency Installation in Kaggle

The Kaggle worker script, `main.py`, checks whether the required AI libraries are available when it starts.

If they are missing, the script automatically installs:

- Ultralytics for YOLO model inference.
- FastPlateOCR for license plate character recognition.

This means users do not need to install these two libraries manually before starting the Kaggle worker. The installation is handled by `main.py` inside the Kaggle environment.

The Kaggle environment may already provide other libraries such as PyTorch, NumPy, and OpenCV. Their availability and compatibility should be checked by the worker environment.

**Important:** Kaggle Cloud GPU Mode is optional. It is not required for users who want to run the models locally.

Cloud processing time depends on internet speed, video size, Kaggle GPU availability, and usage limits.

## 5. Role of the Main Python Files

The project contains several Python files, each responsible for a different part of the system.

| File | Responsibility |
|---|---|
| `gateTest.py` | Main PySide6 desktop application. Provides the user interface and parking management features. |
| `kaggle_runner.py` | Connects the desktop application to Kaggle, manages cloud inference tasks, and retrieves processing results. |
| `result_cache.py` | Manages cached inference results and makes the latest results available to the desktop application. |
| `main.py` | Kaggle GPU worker script. Loads the AI models, installs missing AI dependencies when needed, and processes the submitted videos. |

### Understanding main.py

`main.py` is the main processing script executed in the Kaggle GPU environment.

Its responsibilities include:

1. Checking and installing missing AI dependencies such as Ultralytics and FastPlateOCR.
2. Checking the available GPU and loading the required AI models.
3. Loading the parking-space segmentation model.
4. Loading the YOLO license plate detection model.
5. Processing the submitted video for the selected inference task.
6. Performing parking-space detection or license plate recognition.
7. Saving the processed results for retrieval by the desktop application.

The desktop application communicates with this worker through `kaggle_runner.py`.

## 6. Project Structure

The project files are intended to be kept together in one main project folder.

```text
Smart-Car-Parking-System/
│
├── gateTest.py
├── kaggle_runner.py
├── result_cache.py
├── main.py
│
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
│
├── test_videos

```

**Important:** The current source code may still contain package imports and specific worker paths that refer to subfolders. Those imports and paths must be adjusted to match this flat folder arrangement before running the project.

## 7. Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/thwenangkyawtkay-ops/Smart-Car-Parking-System.git
```

### Step 2: Open the Project Folder

```bash
cd Smart-Car-Parking-System
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

### Step 4: Install Desktop Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Provide the Trained Model Files

For Local Desktop Mode, provide:

- `best.pt`
- `plate_best.pt`

Place them in the model directory configured by the application.

For Kaggle Cloud GPU Mode, upload the required model files to a Kaggle Dataset and ensure the Kaggle notebook can access them.

### Step 6: Run the Desktop Application

```bash
python gateTest.py
```

## 8. Model Training and Cloud GPU Accessibility

One of the main goals of this project is to encourage students who cannot afford powerful GPU hardware to explore AI and computer vision development.

Training and testing deep learning models can require considerable computing resources. However, owning an expensive GPU computer is not the only way to learn and develop AI projects.

Students can use cloud GPU platforms such as **Google Colab and Kaggle** to access GPU computing resources for model training and inference testing.

In this project:

- **Google Colab** was used for training the parking-space segmentation model.
- **Kaggle GPU** was used for cloud-based inference testing and video processing.
- **Local Desktop** mode is also available for computers with suitable hardware.

By using cloud GPU platforms, students can experiment with deep learning models, train their own datasets, and test AI applications without necessarily purchasing an expensive GPU computer.

Cloud platforms have their own usage limits and availability conditions, but they provide an accessible starting point for students who want to learn AI development.

## 9. Technologies Used

**Programming Language**
- Python

**Desktop Application**
- PySide6

**Computer Vision**
- OpenCV
- NumPy

**Artificial Intelligence**
- Ultralytics YOLO26s-Seg
- YOLO License Plate Detection
- FastPlateOCR
- PyTorch

**Database**
- SQLite

**Cloud GPU Platforms**
- Google Colab
- Kaggle

## 10. Database

The application uses SQLite to store parking information, including:

- Vehicle license plate number
- Entry time
- Exit time
- Parking duration
- Parking fee
- Payment status
- Payment method
- Entry and exit image paths

## 11. Limitations

- Local inference performance depends on computer hardware.
- Cloud inference requires an internet connection.
- Kaggle GPU usage is subject to availability and usage limits.
- Cloud processing may take additional time for video uploading, inference, and result downloading.
- OCR performance depends on image quality, lighting, camera angle, and license plate visibility.
- The current demonstration uses selected test videos and images. Full integration with actual live parking CCTV cameras is a future improvement.

## 12. Future Improvements

- Integrate real-time CCTV camera streams.
- Improve Myanmar license plate recognition.
- Connect parking-space occupancy monitoring more directly with vehicle entry and exit management.
- Develop VIP parking management.
- Improve cloud inference speed.
- Add voice announcements and unpaid parking warnings.

## 13. Author

Developed as a student project:

**Myanmar Smart Car Parking Management System**

## 14. Acknowledgements

- Ultralytics for YOLO models.
- FastPlateOCR for license plate character recognition.
- Kaggle for cloud GPU resources.
- Google Colab for model training.
- Open-source Python libraries used in this project.
