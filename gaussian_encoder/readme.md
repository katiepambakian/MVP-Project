# Task 4.1

## Task Specification
Extending the SuperFlex point-cloud encoder to incorporate Gaussian-specific geometric attributes.
In this approach, instead of training the shape splat only on the point cloud, we extend it to include gaussian features.
To enable this we incorporate the attributes into the encoder.

To do this the original network was expanded to include additional channels for the new attributes. The files below outline the changes made to the original model to incorporate this change.

Instead of fully retraining the network, the checkpoint was used as a basis for the model and the new weights were filled as zero. This means that the model would still work as originally intended without finetuning. 
The model is then fine-tuned to find suitable weights for the new attributes. To conduct this the original loss function was used which compares the 


Download the knowledge distillation checkpoint here:
```code
gdown 1D1yYCskaNQwnx-ISDVOtrMg2FCudZelL -O gaussian_aware_encoder_superflex
```


## File structure

```text
gaussian_encoder/
├── __init__.py
├── model.py
├── data.py
├── train.py
├── superflex.py
├── alignment.py
├── prep_samples.py
├── split_data.py
├── utils.py
└── tests/
```

## Files for the version that uses knowledge distillation
Description of helper files in gaussian_encoder:
* data.py - contains the load_gaussians function which loads in the gaussian centre + attributes
* alginment.py - contains align_mesh_to_gaussian which aligns the orientation of a mesh and the gaussian
* train_distillation.py - the training loop for the knowledge distillation guassian aware encoder
* alignment.py - takes the mesh and splat and aligns them
* utils.py - contains the prepare_data function for data processing before training
* prep_samples.py - extracts the mesh ad splat and puts them in the right directories 

## Files used for training/testing
* split_data.py - creating the training/test split from the available meshes


## Files for the version that expented the superflex encoder
### superflex.py
- Contains the new encoder (based on the original StackedPVConv point encoder)
- The main change is that the first layer of the convolutional network has been extended to accept an additional inputs in addition to the XYZ coordinates
- This input is the gaussian attributes
- Originally the pre-trained weights from the checkpoint are preserved and the additional channels weights are zero
- GaussianSuperFlex is the new class that replaces the point encoder

### data.py
- loads the ShapeSplat files
- extracts the gaussian centres as the XYZ
- extracts the desired gaussian attributes

### train.py
- implements a single training loop based on distance between gaussian centres and predicted primitive translation
- current implementation is incorrect and needs to be changed to use the original loss

### tests
- contains file of tests used throughout development
- tests cover all large implementation details
- will be expanded to include tests of the finished implementation and additional files created
- 

## Colab notebook used for all development

Assuming you have cloned the repository and installed the checkpoint. 
At the start of the notebook you must run the setup script found at 

```text
/scripts/setup_colab.py
```

Most of the development was conducted using T4 GPUs.

[Access Notebook for Encoder Development here](https://colab.research.google.com/drive/1KHPLEx2yju6I1-mVsIbqQCm92P4dvO6E?usp=sharing)

[Access Notebook for More compact information on training and running the encoder](https://colab.research.google.com/drive/1GncbfoF3TQdeI88EnQJMNuLq1d71lq3q)
