Gradient Descent Into Madness EEL 5840 Final Project
Group Members: Autumn Palmer | Project Due Date: 12/2/2026

To train the model: Run train.ipynb sequentially, replacing the first argument of train() with the path to the npy file which holds the data, and the second argument with the csv which holds the labels. The last function will return the trained model.
- Currently, the training function will store the model in the working directory, but the path can be changed as required.

To test the model: Run test.ipynb sequentially, replacing the argument of test() with the data to be tested on. test() will return the predictions in [label_num, confidence, x, y, w, h] order, scaled to the original image size. label_num is a scalar value, not a one-hot vector.
- Currently, the code assumes that the model file is stored in the working directory, but the path can be changed as required.

The following packages are required to run all the code:
- keras
- numpy
- pandas
- sklearn
- random
- tensorflow

All the above are included in HiPerGator's Tensorflow 2.18 environment, on which the code was tested.

Additionally, YOLOLoss.py, included with the project, is necessary to train the model.