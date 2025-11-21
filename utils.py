import numpy as np
import math
import matplotlib.pyplot as plt
from matplotlib import colors

"""
utility functions

"""

def euclidean_distance(X, x):

  """
  Calculates the euclidean distance metric between between vector x and all examples
  in dataset X which is (n x d)

  Args:
  X (2d np.array): 2d array of size (n x d)
  x (1d np.array): 1d array of feature values for one xample

  Returns:
  distances (1d np.array): 1d array of euclidean distances

  """

  # TODO
  

  distances = np.sqrt(np.sum((X - x) **2, axis = 1)) #goes acorss the array rows


  return distances


def accuracy_score(y_true, y_pred):

  """
  Calculates the accuracy score beween truth and predictions

  Args:
  y_true (1d np.array): array of truth labels
  y_pred (1d np.array): array of prediction labels

  Returns:
  
  float: accuracy score

  """

  ########################
  #### DO NOT MODIFY #####
  ########################

  accuracy = np.mean(y_true == y_pred)

  return accuracy


def precision_score(y_true, y_pred):

  """
  Calculates the precision score beween truth and predictions

  Args:
  y_true (1d np.array): array of truth labels
  y_pred (1d np.array): array of prediction labels

  Returns:
  float: precision score

  """

  # TODO
  

  TP = np.sum((y_pred == 1) & (y_true == 1)) #true positives
  FP = np.sum((y_pred == 1) & (y_true == 0)) #false positives

  
  if TP + FP == 0:
    precision = 0
  else:
    precision_denominator = (TP+FP)
    precision =  TP / precision_denominator
  return precision


def recall_score(y_true, y_pred):

  """
  Calculates the recall score beween truth and predictions

  Args:
  y_true (1d np.array): array of truth labels
  y_pred (1d np.array): array of prediction labels

  Returns:
  float: recall score

  """

  # TODO

  

  TP = np.sum((y_pred == 1) & (y_true == 1)) #true positives
  FN = np.sum((y_pred == 0) & (y_true == 1)) #false positives

  if TP + FN == 0:
    recall = 0
  else:
    recall_denominator = (TP+FN)
    recall = TP / recall_denominator
  recall


  return recall


def f1_score(y_true, y_pred): #combination of both false postivies and negatives(precision and recall)

  """
  Calculates the f1 score beween truth and predictions

  Args:
  y_true (1d np.array): array of truth labels
  y_pred (1d np.array): array of prediction labels

  Returns:
  float: f1 score

  """

  # TODO
  

  TP= np.sum((y_pred == 1) & (y_true == 1)) #true positives
  FP= np.sum((y_pred == 1) & (y_true == 0)) #false positives
  FN= np.sum((y_pred == 0) & (y_true == 1)) #false negatives

  precision_denominator = (TP+FP)
  precision =  TP / precision_denominator if precision_denominator > 0 else 0
  recall_denominator = (TP + FN)
  recall= TP / recall_denominator if recall_denominator > 0 else 0

  if precision + recall == 0:
    f1 = 0
  else:
    f1 = 2 * (precision * recall) / (precision + recall)

  

  return f1



###############################
#### DO NOT MODIFY BELOW ######
###############################


def load_random_dataset():

  """
  loads random dataset

  Returns:
  X (2d  np.array): An array of size (n x d) 
  y (1d np.array): The array of labels of size n

  """

  X = np.load('../datasets/X_random.npy')
  y = np.load('../datasets/y_random.npy')

  return X, y


def load_circle_dataset():

  """
  loads circle dataset


  Returns:
  X_train (2d  np.array): An array of size (n x d) 
  y_train (1d np.array): The array of labels of size n
  X_val (2d  np.array): An array of size (n x d) 
  y_val (1d np.array): The array of labels of size n
  X_test (2d  np.array): An array of size (n x d) 
  y_test (1d np.array): The array of labels of size n

  """

  X_train = np.load('../datasets/X_circle_train.npy')
  y_train = np.load('../datasets/y_circle_train.npy')
  X_val = np.load('../datasets/X_circle_val.npy')
  y_val = np.load('../datasets/y_circle_val.npy')
  X_test = np.load('../datasets/X_circle_test.npy')
  y_test = np.load('../datasets/y_circle_test.npy')

  return X_train, y_train, X_val, y_val, X_test, y_test


def load_imbalanced_dataset():

  """
  loads random dataset

  Returns:
  X (2d  np.array): An array of size (n x d) 
  y (1d np.array): The array of labels of size n

  """

  X = np.load('../datasets/X_imbalanced.npy')
  y = np.load('../datasets/y_imbalanced.npy')

  return X, y



def plot_decision_boundary(X, y, model, title, resolution=0.02):
   
  """
  Visualizes the decision boundary for a 2D classification problem.

  Parameters:
  - X: Feature matrix (2D, shape: [n_samples, 2])
  - y: Target labels (1D, shape: [n_samples])
  - model: A trained classifier with a predict method
  - resolution: Resolution of the mesh grid (default is 0.02)
  """

  #create figure
  fig, ax = plt.subplots()

  #define the mesh grid over the feature space
  x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
  y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
  xx, yy = np.meshgrid(np.arange(x_min, x_max, resolution), np.arange(y_min, y_max, resolution))

  #predict the class labels for each point in the mesh grid
  Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
  Z = Z.reshape(xx.shape)

  cmap = plt.cm.RdYlBu
  norm = colors.BoundaryNorm(boundaries=np.arange(-0.5, np.max(y) + 1.5), ncolors=cmap.N)
  
  #plot the decision boundary
  ax.contourf(xx, yy, Z, alpha=0.75, cmap=cmap)

  #plot the points in the dataset
  scatter = ax.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k',norm=norm, cmap=cmap, s=50)

  #labels and title
  ax.set_xlabel('Feature 0')
  ax.set_ylabel('Feature 1')
  ax.set_title(title)

 
  unique_classes = np.unique(y)
  class_labels = [f'Class {cls}' for cls in unique_classes]


  handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=cmap(norm(cls)), markersize=10) for cls in unique_classes]


  ax.legend(handles, class_labels, loc='best')

  return fig



def plot_dataset(X, y, title, xlabel='Feature 0', ylabel='Feature 1', legend=True):
   
  """
  Visualizes a dataset

  Parameters:
  - X: Feature matrix (2D, shape: [n_samples, 2])
  - y: Target labels (1D, shape: [n_samples])

  """

  #create figure
  fig, ax = plt.subplots()

  cmap = plt.cm.RdYlBu
  norm = colors.BoundaryNorm(boundaries=np.arange(-0.5, np.max(y) + 1.5), ncolors=cmap.N)
  
  #plot the points in the dataset
  scatter = plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k',norm=norm, cmap=cmap, s=50)

  #labels and title
  ax.set_xlabel(xlabel)
  ax.set_ylabel(ylabel)
  ax.set_title(title)


  unique_classes = np.unique(y)
  class_labels = [f'Class {cls}' for cls in unique_classes]

  
  handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=cmap(norm(cls)), markersize=10) for cls in unique_classes]

  
  ax.legend(handles, class_labels, loc='best')

  return fig, ax


