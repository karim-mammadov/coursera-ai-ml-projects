# IBM AI Capstone Project with Deep Learning

End-to-end satellite agricultural vs. non-agricultural land classification pipeline built with **TensorFlow/Keras** and **PyTorch**, including CNNs and CNN–Vision Transformer (CNN-ViT) hybrid architectures.

## Project Structure

```text
ibm-ai-dl-capstone/
├── src/
│   ├── dataset_generator.py    # Generates images_dataSAT/ (class_0_non_agri, class_1_agri)
│   └── metrics_utils.py        # Shared classification metrics & confusion matrix reporting
├── tests/
│   └── test_pipeline.py        # Pytest unit tests
├── notebooks/
│   ├── 01_comparison_memory_vs_generator_data_loading.ipynb
│   ├── 02_data_loading_and_augmentation_keras.ipynb
│   ├── 03_data_loading_and_augmentation_pytorch.ipynb
│   ├── 04_train_evaluate_keras_classifier.ipynb
│   ├── 05_implement_test_pytorch_classifier.ipynb
│   ├── 06_comparative_analysis_keras_pytorch.ipynb
│   ├── 07_vision_transformers_keras.ipynb
│   ├── 08_vision_transformers_pytorch.ipynb
│   └── 09_land_classification_cnn_transformer_evaluation.ipynb
├── build_notebooks.py
├── execute_notebooks.py
└── requirements.txt
```

## Setup & Execution

```bash
pip install -r requirements.txt
python src/dataset_generator.py
python -m pytest -v
python execute_notebooks.py
```
