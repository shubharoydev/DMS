# Driver Monitoring System (DMS) — Object Detection Using YOLOv8

A computer vision and deep learning project that uses **YOLOv8** to detect driver-related visual conditions and objects from images. The project focuses on dataset preparation, data quality analysis, exploratory data analysis, object detection, model training, fine-tuning, and performance evaluation.

---

## 1. Project Overview

The Driver Monitoring System (DMS) is a machine learning project designed to identify important visual indicators associated with driver attention and vehicle safety.

The project uses a labelled image dataset and trains a YOLOv8 object detection model to recognize five classes:

1. Open Eye
2. Closed Eye
3. Cigarette
4. Phone
5. Seatbelt

Instead of using traditional image classification, where an image is assigned a single label, this project uses object detection. Object detection identifies both **what an object is and where it is located** within an image.

The model predicts:
- The detected object's class.
- The object's bounding box.
- The confidence score associated with the prediction.

The main focus of this project is to develop a structured and reproducible machine learning pipeline, beginning with raw dataset inspection and ending with model evaluation and export.

### Project Scope

This repository documents the machine learning training pipeline.

**Included:**
- Dataset downloading and preparation.
- Dataset structure verification.
- Image and annotation inspection.
- Data cleaning and validation.
- Duplicate image analysis.
- Data leakage checking.
- Exploratory data analysis (EDA).
- Bounding-box feature analysis.
- YOLOv8 model training.
- Model fine-tuning.
- Validation and test evaluation.
- Training reports and model export.

**Not included in the final training scope:**
- Yawning detection or a separate yawning dataset.
- Webcam or live-camera implementation.
- Camera-based real-time monitoring application.
- A complete driver-monitoring deployment system.

The project is focused on the machine learning and object detection pipeline rather than a complete production application.

---

## 2. Objectives

The primary objectives are:

- Build an object detection model for five driver-monitoring classes.
- Understand and prepare a real-world labelled computer vision dataset.
- Identify invalid images and annotation problems before training.
- Analyse duplicate images and reduce data leakage between dataset splits.
- Understand the distribution of classes and bounding-box characteristics.
- Train a YOLOv8 model using transfer learning.
- Fine-tune the trained model to investigate possible performance improvements.
- Compare baseline and fine-tuned models using validation metrics.
- Evaluate the selected model using an independent test dataset.
- Save the model and supporting information for future use.

---

## 3. Dataset Information

### Dataset Source

The project uses the following publicly available Kaggle dataset:

**DMS Driver Monitoring System**

https://www.kaggle.com/datasets/habbas11/dms-driver-monitoring-system

The dataset contains images of driver-related visual conditions and objects, with annotations in YOLO format.

### Detection Classes

| Class ID | Class Name | Description |
|---|---|---|
| 0 | Open Eye | Detects an open eye. |
| 1 | Closed Eye | Detects a closed eye. |
| 2 | Cigarette | Detects a cigarette. |
| 3 | Phone | Detects a mobile phone. |
| 4 | Seatbelt | Detects a seatbelt. |

The class IDs are important because YOLO uses numerical class identifiers in its annotation files.

### Dataset Splits

The dataset is organized into three main subsets:

| Split | Purpose |
|---|---|
| Train | Used to train the model and learn visual patterns. |
| Validation | Used to monitor training and compare model performance. |
| Test | Used for final evaluation on separate data. |

The training dataset teaches the model, the validation dataset helps select and tune the model, and the test dataset provides an independent performance assessment.

The actual number of images used after cleaning can differ from the original dataset count. Therefore, final cleaned image counts should be taken from the notebook's dataset-counting output rather than assumed from the original Kaggle dataset.

---

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language. |
| Google Colab | Cloud-based development and training environment. |
| Kaggle | Source of the image dataset. |
| KaggleHub / Kaggle API | Dataset downloading and access. |
| Ultralytics YOLOv8 | Object detection model and training framework. |
| PyTorch | Deep learning framework used by the model. |
| OpenCV | Image processing and computer vision utilities. |
| NumPy | Numerical operations and array processing. |
| Pandas | Dataset analysis and tabular reports. |
| Matplotlib | Data visualization and plotting. |
| Seaborn | Statistical data visualization. |
| YAML | Dataset configuration and class definitions. |
| Hashing utilities | Identifying duplicate images through file hashes. |
| Python standard libraries | File handling, directory management, validation and reporting. |

### Why These Technologies?

**Python**

Python provides a large ecosystem of machine learning, data processing and computer vision libraries. It also makes experimentation and notebook-based development straightforward.

**Google Colab**

Training deep learning models can require considerable computing resources. Google Colab provides a cloud environment where GPU acceleration can be used when available, avoiding the need to depend entirely on local hardware.

**Kaggle and KaggleHub**

Kaggle provides the original dataset. KaggleHub or the Kaggle API makes it possible to download the dataset programmatically instead of manually downloading and uploading every image.

**Ultralytics YOLOv8**

YOLOv8 is used because it performs object detection in a single model pipeline and supports multiple object classes and bounding-box predictions.

**PyTorch**

PyTorch provides the underlying tensor operations and deep learning infrastructure used by the YOLO training framework.

**OpenCV**

OpenCV is useful for loading, inspecting, manipulating and processing images. It is a standard computer vision library.

**NumPy and Pandas**

NumPy supports numerical calculations and array-based operations. Pandas makes it easier to organize dataset information, inspect annotation statistics and create reports.

**Matplotlib and Seaborn**

These libraries help visualize class distributions, annotation statistics and other dataset characteristics.

**YAML**

YOLO uses a YAML configuration file to describe the dataset location, dataset splits and class names.

---

## 5. Complete Machine Learning Pipeline

The project follows a structured pipeline:

```text
Kaggle Dataset
      |
      v
Dataset Download
      |
      v
Dataset Structure Inspection
      |
      v
Image and Annotation Validation
      |
      v
Duplicate Image Analysis
      |
      v
Data Cleaning
      |
      v
Train / Validation / Test Verification
      |
      v
Exploratory Data Analysis
      |
      v
Bounding-Box Feature Analysis
      |
      v
YOLO Dataset Configuration
      |
      v
YOLOv8 Baseline Training
      |
      v
Fine-Tuning
      |
      v
Validation Comparison
      |
      v
Best Model Selection
      |
      v
Independent Test Evaluation
      |
      v
Model and Report Export
```

Each stage has a specific purpose. The following sections explain what happens and why it is necessary.

---

## 6. Dataset Download and Initial Inspection

The first stage downloads the dataset from Kaggle into the working environment.

After downloading, the code checks the dataset directory structure to identify:
- Training images.
- Validation images.
- Test images.
- Annotation files.
- Dataset configuration information.
- Missing or unexpected files.

### Why Is This Step Necessary?

A machine learning model cannot train correctly if the dataset structure is incorrect or if the expected image and annotation files are missing.

Initial inspection helps identify problems before the training process begins.

It also makes the dataset preparation process reproducible because the dataset can be obtained and inspected through code.

---

## 7. Image and Annotation Validation

The dataset contains images and corresponding annotation files.

The project checks whether the images and labels are usable before they are passed to the model.

The inspection process considers:
- Whether image files can be opened.
- Whether corresponding label files exist.
- Whether annotation values are valid.
- Whether class IDs belong to the expected five classes.
- Whether bounding-box coordinates are within valid normalized ranges.
- Whether annotation rows have the expected YOLO structure.
- Whether empty annotations are handled correctly.

### YOLO Annotation Format

YOLO object detection annotations normally use the following structure:

```text
class_id x_center y_center width height
```

For example:

```text
0 0.512 0.423 0.120 0.180
```

This represents one labelled object.

| Field | Meaning |
|---|---|
| class_id | Numerical ID of the detected class. |
| x_center | Horizontal centre of the bounding box. |
| y_center | Vertical centre of the bounding box. |
| width | Bounding-box width. |
| height | Bounding-box height. |

The coordinates are normalized, meaning they are represented relative to the image dimensions, usually between 0 and 1.

### Why Are Annotations Important?

YOLO learns from both the image and its annotations.

The image provides visual information, while the annotation tells the model:
- Which object is present.
- Which class it belongs to.
- Where the object is located.

Incorrect annotations can teach the model incorrect visual patterns. Therefore, annotation validation is an important part of the project.

---

## 8. Data Cleaning

Data cleaning is performed before model training to improve dataset quality.

The cleaning process checks for:
- Corrupted images.
- Invalid annotation files.
- Incorrect annotation values.
- Unexpected class IDs.
- Invalid bounding boxes.
- Duplicate images.
- Annotation inconsistencies.

Invalid or conflicting records are handled according to the cleaning logic in the notebook. The purpose is to prepare a usable dataset without silently changing the meaning of the original labels.

### Why Is Data Cleaning Necessary?

A deep learning model learns patterns from the examples provided during training.

If the dataset contains incorrect images or incorrect labels, the model may learn misleading patterns.

For example:
- A corrupted image cannot provide useful visual information.
- An incorrect class ID can associate an object with the wrong category.
- An invalid bounding box can create an incorrect training target.
- Conflicting annotations can make identical visual content appear to have different labels.

Cleaning helps reduce these problems before training.

### Important Principle

Data cleaning does not mean removing every image that has no annotation.

An image with no annotated target can be a valid negative example. Such images can teach an object detector that certain objects are absent.

Therefore, empty annotations and invalid annotations should be treated differently.

---

## 9. Duplicate Image Detection

The project uses image hashing to identify duplicate images.

A cryptographic hash such as SHA-256 can generate a unique fingerprint from the contents of an image file.

The code calculates image hashes and compares them to identify files with identical content.

### How Does It Work?

1. Read an image file.
2. Calculate its SHA-256 hash.
3. Store the hash with its file information.
4. Compare hashes across the dataset.
5. Identify images with matching hashes.
6. Inspect duplicate groups and their associated annotations.

If two files contain exactly the same bytes, their SHA-256 hashes will match.

### Why Is Duplicate Detection Important?

Suppose the same image appears in both the training and test datasets.

The model may effectively encounter the same image during training and evaluation. This can make the test result look better than the model's actual ability to generalize to new images.

Duplicate detection helps identify this problem.

### Annotation Conflict Analysis

The project also checks whether duplicate images have matching or conflicting annotations.

For example, the same image might be labelled as one class in one location and another class in a different location.

Such inconsistencies need attention because the model should not receive contradictory training targets for identical visual content.

---

## 10. Data Leakage Verification

Data leakage happens when information from the evaluation dataset unintentionally enters the training process.

For an image detection project, duplicate images appearing across different dataset splits are one possible source of leakage.

The project checks image hashes across the training, validation and test splits.

### Why Is This Important?

The purpose of a test dataset is to measure how well the model performs on data it did not learn from during training.

If identical images exist in both training and test sets, the evaluation may not represent genuine generalization.

Checking for duplicate overlap helps make the evaluation more trustworthy.

**Note:** Exact hash matching identifies byte-identical files. It does not necessarily identify visually similar images that have been resized, compressed, cropped or otherwise modified.

---

## 11. Exploratory Data Analysis (EDA)

Exploratory Data Analysis is performed to understand the dataset before training the model.

The project examines:
- Number of images in each dataset split.
- Number of annotations.
- Distribution of the five classes.
- Bounding-box dimensions.
- Bounding-box positions.
- Object sizes and aspect ratios.

### Why Is EDA Necessary?

Before training a model, it is useful to understand what kind of data the model will receive.

For example:
- One class may have many more examples than another.
- Some objects may occupy very small image regions.
- Some classes may appear at different positions in the images.
- The dataset may contain an uneven distribution of object sizes.

EDA helps identify these characteristics and makes it easier to understand the training and evaluation results.

### Class Distribution

Class distribution analysis measures how frequently each object class appears in the annotations.

The five classes are:

- Open Eye
- Closed Eye
- Cigarette
- Phone
- Seatbelt

An uneven class distribution may affect how well the model learns each class.

For example, a model may learn a frequently occurring class more effectively than a class with fewer labelled examples.

EDA helps identify such imbalances.

---

## 12. Bounding-Box Feature Engineering

The project calculates additional information from the YOLO bounding boxes.

The features include:

- Bounding-box centre X.
- Bounding-box centre Y.
- Bounding-box width.
- Bounding-box height.
- Bounding-box area.
- Bounding-box aspect ratio.

These values are derived from the original YOLO annotation coordinates.

### Bounding-Box Centre

The centre coordinates describe where an object is located in the image.

```text
x_center
y_center
```

### Bounding-Box Area

The normalized bounding-box area can be calculated as:

```python
area = width * height
```

It provides an approximate indication of the object's relative size in the image.

### Aspect Ratio

The aspect ratio describes the shape of the bounding box.

```python
aspect_ratio = width / height
```

It helps understand whether objects tend to have wider or taller bounding boxes.

### Why Is Feature Engineering Used?

In this project, bounding-box feature engineering is mainly used for dataset analysis and understanding the distribution of objects.

It is important to distinguish this from the model's internal learning process.

**These manually calculated bounding-box statistics are not additional input features supplied to YOLOv8.** YOLO learns visual representations automatically from the training images and their annotations.

---

## 13. YOLOv8 Object Detection

The main detection architecture used in this project is YOLOv8n.

YOLO stands for **You Only Look Once**.

It is an object detection approach that predicts object classes and bounding boxes through a single model inference pipeline.

### Why YOLOv8?

YOLOv8 was selected because:
- It supports multi-class object detection.
- It predicts object locations using bounding boxes.
- It supports transfer learning.
- It provides a straightforward training interface.
- It includes built-in evaluation tools.
- It supports model checkpoint saving and inference.
- Its smaller model variants are suitable for experimentation with limited computing resources.

### Why YOLOv8n?

The `n` represents the Nano model variant.

YOLOv8n is a lightweight version intended to reduce computational requirements compared with larger model variants.

This makes it a practical starting point for a project that needs to experiment with object detection in a cloud notebook environment.

### How Does YOLO Work?

At a high level:

1. The input image is passed to the model.
2. The image is preprocessed into the model's required input format.
3. The neural network extracts visual features.
4. The detection head predicts object locations and class information.
5. The model produces bounding boxes, class predictions and confidence scores.
6. Predictions can be filtered using confidence and non-maximum suppression settings.

The result is a collection of detected objects with their predicted locations and classes.

---

## 14. Transfer Learning

The project uses pretrained YOLOv8n weights as the starting point for training.

This is an example of **transfer learning**.

Instead of learning all visual patterns from the beginning, the model starts with weights learned from a previous training task and adapts them to the five classes in the DMS dataset.

### Why Transfer Learning?

Training a deep learning model from random initialization can require:
- More training data.
- More computational resources.
- More training time.
- More experimentation.

A pretrained model already contains useful visual feature representations.

Fine-tuning these representations for the DMS dataset can make the training process more practical.

### What Does the Model Learn?

The model learns visual patterns associated with:
- Open eyes.
- Closed eyes.
- Cigarettes.
- Mobile phones.
- Seatbelts.

It also learns to predict where these objects appear within an image.

---

## 15. Baseline Model Training

The first training stage produces the baseline model.

The baseline model establishes an initial performance reference before additional fine-tuning.

The notebook uses YOLOv8n and trains it using the cleaned dataset configuration.

### Main Training Concepts

| Parameter | Purpose |
|---|---|
| Epochs | Number of complete training passes over the training dataset. |
| Batch size | Number of training images processed in one batch. |
| Image size | Target input image dimension used by the training pipeline. |
| Optimizer | Algorithm used to update model weights. |
| Learning rate | Controls the size of weight updates. |
| Patience | Controls early stopping when monitored performance stops improving. |
| Pretrained weights | Provide the initial model parameters. |

### Training Configuration

The notebook's baseline configuration uses the following planned settings:

| Parameter | Configuration |
|---|---|
| Model | YOLOv8n |
| Maximum epochs | 80 |
| Image size | 640 |
| Batch size | 16 |
| Optimizer | AdamW |
| Initial learning rate | 0.001 |
| Early stopping patience | 20 |

These are maximum or configured values. Early stopping may finish training before the maximum number of epochs.

### Why Use Epochs?

An epoch represents one complete pass through the training dataset.

During training, the model repeatedly processes images and adjusts its weights to reduce prediction errors.

More epochs can provide additional learning opportunities, but training for too long can lead to overfitting.

### Why Use Batch Size?

Batch size determines how many images are processed together before the optimizer updates the model weights.

A batch size of 16 means that the model processes up to 16 images in a training batch.

Batch size affects:
- Memory consumption.
- Training speed.
- Gradient estimation.
- Training stability.

### Why Use AdamW?

AdamW is an optimization algorithm that adapts the learning rate for individual model parameters and decouples weight decay from the gradient update.

It is used to optimize the model's parameters during training.

### Why Use Early Stopping?

Early stopping helps prevent unnecessary training when validation performance stops improving.

For example, if the model stops achieving better validation results for the configured patience period, training can stop automatically.

This can save computational resources and reduce the risk of overfitting.

---

## 16. Fine-Tuning

After baseline training, the project performs an additional fine-tuning stage using the best baseline checkpoint.

Fine-tuning means continuing model training from previously learned weights using a different training configuration.

The purpose is to investigate whether additional optimization can improve detection performance.

### Fine-Tuning Configuration

The notebook's fine-tuning stage is configured with:

| Parameter | Configuration |
|---|---|
| Starting checkpoint | Best baseline checkpoint |
| Maximum epochs | 20 |
| Optimizer | AdamW |
| Learning rate | 0.0003 |
| Freeze | 10 |
| Early stopping patience | 8 |

### Why Fine-Tune the Model?

The baseline model has already learned useful visual features.

Fine-tuning gives the model another opportunity to adapt its parameters to the target dataset.

A smaller learning rate is used to make more gradual updates and reduce the risk of disrupting previously learned features.

### What Does Freeze Mean?

Freezing layers means preventing selected model layers from being updated during training.

This can help preserve some previously learned feature representations while allowing other parts of the model to adapt.

The exact layers affected depend on the model's architecture and the framework's freezing configuration.

### Is Fine-Tuning Always Better?

No.

Fine-tuning does not guarantee improved performance.

The baseline and fine-tuned models must be compared using the validation dataset. The better-performing candidate should be selected based on the evaluation criterion defined in the notebook.

---

## 17. Baseline vs Fine-Tuned Model Comparison

After the training stages, the project compares the baseline and fine-tuned candidates.

The comparison uses validation performance.

The notebook uses **mAP50–95** as the principal model-selection metric.

### Why Compare Models?

A model with more training or additional fine-tuning is not automatically better.

Comparing the two candidates helps determine whether the additional training actually improved detection quality.

The selected model is then evaluated on the independent test dataset.

### Best Checkpoint vs Last Checkpoint

YOLO training can save different checkpoints.

| Checkpoint | Meaning |
|---|---|
| `best.pt` | Checkpoint with the best monitored validation performance during training. |
| `last.pt` | Checkpoint saved at the end of the training process. |

The best checkpoint is generally the more appropriate candidate when the objective is to use the strongest validation-performing model.

---

## 18. Model Evaluation

Model evaluation measures how effectively the trained model detects objects that were not used for training.

The project evaluates the selected model using the test dataset.

The main evaluation metrics are:

- Precision.
- Recall.
- IoU.
- mAP50.
- mAP50–95.

### 18.1 Precision

Precision measures how many predicted positive detections are correct.

```text
Precision = TP / (TP + FP)
```

Where:

- TP = True Positives.
- FP = False Positives.

High precision means that a larger proportion of the model's predictions are correct.

### 18.2 Recall

Recall measures how many actual objects the model successfully detects.

```text
Recall = TP / (TP + FN)
```

Where:

- TP = True Positives.
- FN = False Negatives.

High recall means that the model detects a larger proportion of the objects present in the dataset.

### 18.3 Intersection over Union (IoU)

IoU measures the overlap between a predicted bounding box and its ground-truth bounding box.

```text
IoU = Intersection Area / Union Area
```

A higher IoU indicates a better overlap between the predicted and actual object locations.

### 18.4 mAP50

Mean Average Precision at IoU 0.50 measures detection performance using an IoU threshold of 0.50.

A predicted bounding box must meet the required overlap threshold to count as a correct detection, subject to the evaluation matching rules.

### 18.5 mAP50–95

mAP50–95 evaluates the model across multiple IoU thresholds, from 0.50 to 0.95, generally in increments of 0.05.

It provides a more demanding evaluation of object detection performance because it considers different levels of bounding-box accuracy.

### Why Use Multiple Metrics?

One metric alone cannot fully describe the performance of an object detector.

For example:
- Precision helps understand false detections.
- Recall helps understand missed objects.
- mAP50 measures detection performance at a relatively moderate overlap threshold.
- mAP50–95 provides a broader assessment of detection and localization quality.

Using multiple metrics gives a more complete understanding of model performance.

---

## 19. Image Preprocessing and Input Size

The model uses an image size of 640 in the training configuration.

Image preprocessing is an important part of deep learning because neural networks require inputs in a consistent tensor format.

YOLO's preprocessing pipeline handles the required image transformations, including resizing and padding where appropriate.

### Why Use 640?

A consistent input size makes the training process manageable and allows the model to process images using a standard input configuration.

The selected image size also affects:
- GPU memory usage.
- Training speed.
- Detection of small objects.
- Model performance.

Higher input resolution may help with small-object detection, but it also increases computational requirements.

The dataset-cleaning stage and the model-preprocessing stage are separate. The original image files do not need to be manually resized just because the model uses an input size of 640.

---

## 20. Dataset YAML Configuration

YOLO uses a YAML file to understand the dataset structure and class names.

A typical YOLO dataset configuration looks like this:

```yaml
path: /path/to/clean_dataset

train: train/images
val: valid/images
test: test/images

names:
  0: Open Eye
  1: Closed Eye
  2: Cigarette
  3: Phone
  4: Seatbelt
```

The actual paths are generated or configured by the notebook.

### Why Is YAML Used?

The YAML file provides the model framework with:
- The root dataset directory.
- The training image directory.
- The validation image directory.
- The test image directory.
- The class names and numerical IDs.

This keeps dataset configuration separate from the model training code.

It also makes the training process easier to reproduce and maintain.

---

## 21. Hyperparameter Tuning

The notebook contains an optional hyperparameter-tuning stage.

Hyperparameters are settings that control how the model is trained.

Examples include:
- Learning rate.
- Batch size.
- Number of epochs.
- Optimizer.
- Data augmentation settings.
- Model freezing settings.

The optional tuning stage is disabled by default in the current notebook configuration.

### Why Is Hyperparameter Tuning Useful?

Different parameter combinations can produce different results.

Tuning helps investigate whether an alternative configuration improves model performance.

However, tuning can increase training time and computational cost. It should be performed when there is a clear reason to investigate the effect of different settings.

The baseline and fine-tuning stages provide the main training and comparison workflow.

---

## 22. Model Saving and Export

After training and evaluation, the notebook saves the relevant model checkpoints and supporting information.

The purpose of exporting the model is to make the trained weights reusable without repeating the entire training process.

A trained YOLO model checkpoint can be loaded later for inference on compatible image inputs.

The notebook may also save supporting files such as:
- Dataset configuration YAML.
- Training metrics.
- Evaluation reports.
- CSV audit files.
- Training configuration information.
- Project documentation.
- Exported model archive.

The exact files generated depend on which notebook cells are executed and which export options are enabled.

### Why Save the Best Model?

Training a deep learning model can take significant time.

Saving the best checkpoint allows the model to be reused for later experiments, evaluation or inference.

It also provides a reference point for comparing future training configurations.

---

## 23. Project Code Organization

The project is organized as a notebook-based machine learning workflow.

The major logical sections are:

| Section | Responsibility |
|---|---|
| Environment setup | Install dependencies and prepare the runtime. |
| Dataset download | Download the Kaggle dataset. |
| Dataset inspection | Check files, directories and annotations. |
| Data audit | Identify invalid records and annotation problems. |
| Duplicate analysis | Identify duplicate images and conflicting labels. |
| Data cleaning | Prepare the cleaned dataset. |
| Leakage verification | Check duplicate overlap across dataset splits. |
| EDA | Understand the image and class distributions. |
| Feature analysis | Analyse bounding-box characteristics. |
| YAML generation | Configure the dataset for YOLO. |
| Baseline training | Train the initial YOLOv8n model. |
| Fine-tuning | Continue training from the baseline checkpoint. |
| Model comparison | Compare validation performance. |
| Test evaluation | Evaluate the selected model independently. |
| Export | Save checkpoints and supporting reports. |

This separation makes the notebook easier to understand, debug and maintain.

---

## 24. Reproducibility and Data Integrity

Reproducibility means that the project should be structured so that another person can understand and repeat the major steps.

The project supports reproducibility through:
- Programmatic dataset downloading.
- Dataset structure checks.
- Annotation validation.
- Duplicate detection.
- Dataset split verification.
- Explicit model configuration.
- Separate training and evaluation stages.
- Saved checkpoints and reports.

### Why Is Reproducibility Important?

Machine learning results depend on the dataset, preprocessing, model configuration and training process.

If these details are not documented, it becomes difficult to understand how a particular result was obtained.

A structured notebook makes it easier to repeat experiments and compare changes.

---

## 25. Future Improvements

Possible future improvements include:

- Increasing dataset diversity.
- Improving annotation quality.
- Investigating class imbalance.
- Experimenting with larger YOLO model variants.
- Comparing different image resolutions.
- Performing systematic hyperparameter tuning.
- Evaluating performance under different lighting and occlusion conditions.
- Adding explainability and error-analysis reports.
- Investigating temporal analysis using sequential image frames.
- Building a separate inference application using the exported model.

These are possible extensions and are not claimed as completed features of the current training pipeline.

---

## 26. Important Machine Learning Concepts Used

| Concept | Meaning in This Project |
|---|---|
| Computer Vision | Teaching a computer to extract useful information from images. |
| Deep Learning | Learning visual patterns using neural networks. |
| Object Detection | Identifying objects and their locations in images. |
| YOLO | Object detection architecture used for predictions. |
| Transfer Learning | Starting from pretrained weights and adapting the model to the target dataset. |
| Fine-Tuning | Continuing training to improve adaptation to the target dataset. |
| Annotation | Providing class labels and bounding-box coordinates. |
| Data Cleaning | Identifying and handling invalid or inconsistent data. |
| Data Leakage | Unintended overlap between training and evaluation information. |
| EDA | Analysing the dataset before model training. |
| Bounding Box | Rectangle describing the location of an object. |
| Epoch | One complete pass through the training dataset. |
| Batch Size | Number of samples processed together in one training batch. |
| Learning Rate | Controls the size of model weight updates. |
| Optimizer | Algorithm used to update model weights. |
| Precision | Measures the correctness of positive predictions. |
| Recall | Measures how many actual objects were detected. |
| IoU | Measures overlap between predicted and actual bounding boxes. |
| mAP | Measures object detection performance across classes and confidence levels. |
| Checkpoint | Saved model weights from a training run. |

---

## 27. Conclusion

This project demonstrates a complete and structured computer vision training workflow using YOLOv8n.

It begins with a publicly available labelled dataset and applies data inspection, annotation validation, cleaning, duplicate detection and leakage verification before model training.

Exploratory data analysis and bounding-box feature analysis help understand the dataset. The cleaned dataset is then used to train a baseline YOLOv8n model, followed by a fine-tuning stage. The baseline and fine-tuned candidates are compared using validation metrics, and the selected model is evaluated on the test dataset.

The project emphasizes not only training a deep learning model but also understanding the importance of data quality, annotation correctness, model configuration, evaluation metrics and reproducibility.

**The central idea is that a reliable machine learning model depends on more than the neural network itself. Dataset quality, correct annotations, appropriate training, independent evaluation and reproducible experimentation are equally important.**

---

## 28. Dataset and Reference

- **Dataset:** [DMS Driver Monitoring System — Kaggle](https://www.kaggle.com/datasets/habbas11/dms-driver-monitoring-system)
- **Model framework:** [Ultralytics YOLO](https://docs.ultralytics.com/)
- **Deep learning framework:** [PyTorch](https://pytorch.org/)
- **Computer vision library:** [OpenCV](https://opencv.org/)
- **Development environment:** [Google Colab](https://colab.research.google.com/)

---

## 29. Project Status

The repository documentation describes the machine learning training pipeline and its methodology.

The actual trained weights, training outputs, evaluation reports and generated artifacts should be considered available only when they are included in the repository or generated by running the notebook.

No specific accuracy, precision, recall or mAP result is claimed in this README. Actual performance values should be reported from the final test evaluation.

**Project Focus:** Driver Monitoring System — Five-Class Object Detection Using YOLOv8n.

**Final Training Classes:** Open Eye, Closed Eye, Cigarette, Phone and Seatbelt.

**Training Scope:** Dataset Preparation → Data Cleaning → EDA → YOLOv8n Training → Fine-Tuning → Validation → Test Evaluation.
