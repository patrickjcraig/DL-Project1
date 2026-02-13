# DL-Project1

A comprehensive Deep Learning project implementing and comparing Multi-Layer Perceptron (MLP) and Convolutional Neural Network (CNN) architectures for image classification tasks on MNIST and KMNIST datasets.

## 📋 Overview

This project explores various deep learning architectures and techniques for handwritten character recognition. It includes:

- **MLP (Multi-Layer Perceptron)**: Fully connected neural network with configurable layers, activation functions, and hyperparameters
- **CNN (Convolutional Neural Network)**: Convolutional architecture with batch normalization, pooling strategies, and multiple layer configurations
- Comprehensive testing and validation on MNIST and KMNIST datasets
- Data augmentation techniques and performance analysis
- Detailed results with confusion matrices, learning curves, and accuracy metrics

## 🚀 Features

- ✅ Flexible MLP architecture with customizable:
  - Layer units and depths
  - Activation functions (ReLU, Tanh, etc.)
  - Optimizers (Adam, SGD, RMSprop)
  - Dropout rates for regularization
  
- ✅ Advanced CNN implementation with:
  - Configurable convolutional layers
  - Batch normalization support
  - Multiple pooling strategies (Max, Average)
  - Flexible kernel sizes and filter configurations
  
- ✅ Extensive experimentation:
  - Multiple augmentation approaches
  - Activation function comparisons
  - Learning rate optimization
  - Validation and test accuracy tracking

## 📦 Installation

### Prerequisites

- Python 3.7+
- TensorFlow 2.x
- NumPy
- Matplotlib (for visualization)
- Jupyter Notebook (for testing notebooks)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/patrickjcraig/DL-Project1.git
cd DL-Project1
```

2. Install dependencies:
```bash
pip install tensorflow numpy matplotlib jupyter
```

## 🔧 Usage

### MLP Model

```python
from models.MLP import create_mlp

# Define configuration
input_shape = (28, 28, 1)  # MNIST image shape
num_classes = 10
layer_units = {0: 256, 1: 128}  # Two hidden layers

# Create model
model = create_mlp(
    input_shape=input_shape,
    num_classes=num_classes,
    layer_units=layer_units,
    activation='relu',
    learning_rate=0.001,
    optimizer='adam',
    dropout_rate=0.5
)

model.summary()
```

### CNN Model

```python
from models.CNN import create_cnn_model

# Define hyperparameters
hyperparameters = {
    'num_layers': 3,
    'filters': [32, 64, 64],
    'kernel_sizes': [(3, 3), (3, 3), (3, 3)],
    'activations': ['relu', 'relu', 'relu'],
    'dense_units': 64,
    'dense_activation': 'relu',
    'pooling': 'max',
    'batch_normalization': True
}

# Create model
model = create_cnn_model(
    input_shape=(28, 28, 1),
    num_classes=10,
    hyperparameters=hyperparameters
)

model.summary()
```

## 📊 Results

The project includes comprehensive testing results in the `testing/` directory:

- **Best MLP Performance**: ~96.7% validation accuracy with 2000-unit hidden layer
- **Augmentation Studies**: Multiple augmentation techniques tested and compared
- **Activation Comparisons**: ReLU vs. Tanh performance analysis
- **Confusion Matrices**: Detailed error analysis for different model configurations

### Key Findings

- Data augmentation significantly improves model generalization
- Batch normalization in CNNs provides stable training
- Dropout regularization effectively reduces overfitting
- ReLU activation generally outperforms Tanh for this task

## 📁 Project Structure

```
DL-Project1/
├── models/
│   ├── MLP.py              # Multi-Layer Perceptron implementation
│   └── CNN.py              # Convolutional Neural Network implementation
├── testing/
│   ├── MLP-testing.ipynb   # MLP experiments and results
│   ├── CNN-testing.ipynb   # CNN experiments and results
│   ├── results.json        # Comprehensive results data
│   ├── best_model.h5       # Trained model checkpoint
│   └── *.png               # Visualization plots
├── DL_Project1.pdf         # Detailed project report
├── README.md               # This file
└── LICENSE                 # MIT License

```

## 📚 Resources and References

### Datasets
- [MNIST](https://yann.lecun.com/exdb/mnist/) - Handwritten digit database
- [KMNIST](https://github.com/rois-codh/kmnist) - Japanese character database

### Related Research
- [Deep Learning for Classical Japanese Literature](https://arxiv.org/pdf/1812.01718) - KMNIST dataset paper
- [Manifold Mixup](https://github.com/vikasverma1077/manifold_mixup) - Best performing model on KMNIST
- [ResNet-1k](https://github.com/KaimingHe/resnet-1k-layers) - Deep residual networks
- [Mixup: Beyond Empirical Risk Minimization](https://github.com/facebookresearch/mixup-cifar10) - Data augmentation technique

### Tools and Libraries
- [TensorFlow Transforms (TFT)](https://www.tensorflow.org/tfx/tutorials/transform/simple) - Data preprocessing
- [Beta-VAE TensorFlow](https://github.com/alecGraves/BVAE-tf) - Variational autoencoder implementation

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

**Patrick J. Craig**

- GitHub: [@patrickjcraig](https://github.com/patrickjcraig)

## 🙏 Acknowledgments

- MNIST and KMNIST dataset creators
- TensorFlow and Keras teams
- Research papers and implementations referenced in this project

---

For detailed methodology, experiments, and results, please refer to the [project report](DL_Project1.pdf).
