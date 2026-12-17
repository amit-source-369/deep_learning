# Deep Learning & Machine Learning Mini Projects

A collection of hands-on notebooks and mini projects implementing core machine learning and deep learning concepts using **PyTorch**, **TensorFlow / Keras**, and **scikit-learn**.

## What's Inside

- **Foundations & Neural Networks**
  - Perceptrons, backpropagation, ANNs, CNNs, and Keras Functional API (`11_DL_foundation.ipynb`, `11_ANN.ipynb`, `11_CNN.ipynb`, `Tensorflow/`)
  - PyTorch basics, custom networks, and transfer learning (`network.ipynb`, `nn.ipynb`, `small_project.ipynb`, `pretrained.ipynb`, `project.ipynb`)
- **Sequence Models (RNN / LSTM)**
  - Simple RNN, text tokenization / sentiment basics, and LSTM next-word generator (`RNN/`)
- **Mini Projects**
  - **Cat vs. Dog Classifier**: ResNet18 PyTorch model (`cat_dog_model.pth`) deployed with a Streamlit web app (`app.py`)
  - **Customer Churn Prediction**: ANN on `Churn_Modelling.csv` (`Churn_Project/churn.ipynb`)
  - **GRE Admission Prediction**: Neural network regression on `Admission_Predict (1).csv` (`gre_admission_dataset/gre.ipynb`)
  - **MNIST Digit Classification**: Handwritten digit classifier (`MNIST_Project/mnist.ipynb`)

## Setup

```bash
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# Linux / macOS:
# source venv/bin/activate

pip install -r requirements.txt
```

## Running

- **Notebooks:**
  ```bash
  jupyter lab
  ```
- **Cat vs. Dog Streamlit App:**
  ```bash
  streamlit run app.py
  ```
