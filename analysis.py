from os.path import join, dirname, abspath, exists
from os import mkdir
from utils import load_random_dataset, plot_decision_boundary, plot_dataset, accuracy_score,\
                load_circle_dataset, load_imbalanced_dataset, f1_score, precision_score, recall_score
from knn import KNN
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import KFold
from sklearn.model_selection import train_test_split


# directory where plots are saved do not modify
plots_directory = join(dirname(abspath(__file__)), '..', 'plots')
if not exists(plots_directory):
    mkdir(plots_directory)


def part1():
    """Train a knn model with n_neighbors=3 on the random dataset and save the decision boundary plot."""

    X, y = load_random_dataset()
    model = KNN(n_neighbors=3)
    model.train(X, y)

    fig = plot_decision_boundary(X, y, model, title='Part 1: KNN (k=3)', resolution=0.02)
    accuracy_value = accuracy_score(y, model.predict(X))

    print(f'Part 1 - Accuracy: {np.round(accuracy_value,3)}')
    fig.savefig(join(plots_directory, 'part1.png'))
    plt.close(fig)


def part2a():
    """Create three figures to display the circle dataset and save them."""

    X_train, y_train, X_val, y_val, X_test, y_test = load_circle_dataset()

    fig, _ = plot_dataset(X_train, y_train, title="Training Set")
    fig.savefig(join(plots_directory, 'part2a_train.png'))
    plt.close(fig)

    fig, _ = plot_dataset(X_val, y_val, title="Validation Set")
    fig.savefig(join(plots_directory, 'part2a_val.png'))
    plt.close(fig)

    fig, _ = plot_dataset(X_test, y_test, title="Test Set")
    fig.savefig(join(plots_directory, 'part2a_test.png'))
    plt.close(fig)


def part2b(min_n_neighbors=1, max_n_neighbors=100):
    """Perform hyperparameter tuning for n_neighbors on the circle dataset using the provided validation set."""

    X_train, y_train, X_val, y_val, X_test, y_test = load_circle_dataset()

    #track variables (kept for compatibility with your code style)
    optimal_n_neighbors = 0
    training_accuracy_k_1 = 0
    validation_accuracy_k_1 = 0
    training_accuracy_k_optimal = 0
    validation_accuracy_k_optimal = 0
    testing_accuracy_k_optimal = 0
    training_accuracy_k_100 = 0
    validation_accuracy_k_100 = 0

    #evaluate K from min_n_neighbors to max_n_neighbors on train and val
    ks = np.arange(min_n_neighbors, max_n_neighbors + 1)
    train_acc_list = []
    val_acc_list = []
    for k in ks:
        model = KNN(n_neighbors=k)
        model.train(X_train, y_train)
        train_acc = np.mean(model.predict(X_train) == y_train)
        val_acc = np.mean(model.predict(X_val) == y_val)
        train_acc_list.append(train_acc)
        val_acc_list.append(val_acc)

    train_acc_list = np.array(train_acc_list)
    val_acc_list = np.array(val_acc_list)

    #choose optimal k: max validation accuracy, break ties by largest k
    if val_acc_list.size == 0:
        optimal_n_neighbors = min_n_neighbors
    else:
        max_val = np.max(val_acc_list)
        tie_indices = np.where(val_acc_list == max_val)[0]
        optimal_index = int(np.max(tie_indices))
        optimal_n_neighbors = int(ks[optimal_index])

   
    #k = 1
    model_k1 = KNN(n_neighbors=1)
    model_k1.train(X_train, y_train)
    training_accuracy_k_1 = np.mean(model_k1.predict(X_train) == y_train)
    validation_accuracy_k_1 = np.mean(model_k1.predict(X_val) == y_val)

    #k = optimal
    model_opt = KNN(n_neighbors=optimal_n_neighbors)
    model_opt.train(X_train, y_train)
    training_accuracy_k_optimal = np.mean(model_opt.predict(X_train) == y_train)
    validation_accuracy_k_optimal = np.mean(model_opt.predict(X_val) == y_val)
    testing_accuracy_k_optimal = np.mean(model_opt.predict(X_test) == y_test)

    #k = 100
    model_k100 = KNN(n_neighbors=100)
    model_k100.train(X_train, y_train)
    training_accuracy_k_100 = np.mean(model_k100.predict(X_train) == y_train)
    validation_accuracy_k_100 = np.mean(model_k100.predict(X_val) == y_val)

    #print required numeric outputs 
    print('Part 2b Optimal n_neighbors:', optimal_n_neighbors)
    print(f'Part 2b - Training Accuracy (K=1): {np.round(training_accuracy_k_1,3)}')
    print(f'Part 2b - Validation Accuracy (K=1): {np.round(validation_accuracy_k_1,3)}')
    print(f'Part 2b - Training Accuracy (K={optimal_n_neighbors}): {np.round(training_accuracy_k_optimal,3)}')
    print(f'Part 2b - Validation Accuracy (K={optimal_n_neighbors}): {np.round(validation_accuracy_k_optimal,3)}')
    print(f'Part 2b - Testing Accuracy (K={optimal_n_neighbors}): {np.round(testing_accuracy_k_optimal,3)}')
    print(f'Part 2b - Training Accuracy (K=100): {np.round(training_accuracy_k_100,3)}')
    print(f'Part 2b - Validation Accuracy (K=100): {np.round(validation_accuracy_k_100,3)}')

    #save train vs validation accuracy curve
    fig, ax = plt.subplots()
    ax.plot(ks, train_acc_list, label='Train Accuracy')
    ax.plot(ks, val_acc_list, label='Validation Accuracy')
    ax.set_xlabel('k (n_neighbors)')
    ax.set_ylabel('Accuracy')
    ax.set_title('Part 2b: Hyperparameter Tuning (train vs validation)')
    ax.legend()
    fig.savefig(join(plots_directory, 'part2b_hyperparameter_tuning_plot.png'))
    plt.close(fig)

    #save decision boundary for k=1 (overlayed on training set)
    out_path = join(plots_directory, 'part2b_k=1.png')
    try:
        fig = plot_decision_boundary(X_train, y_train, model_k1, title='Part2b: K=1')
        fig.savefig(out_path)
        plt.close(fig)
    except Exception:
        fig, ax = plt.subplots()
        ax.scatter(X_train[:, 0], X_train[:, 1], c=y_train, edgecolors='k', s=40)
        ax.set_title('Part2b: K=1 (fallback)')
        fig.savefig(out_path)
        plt.close(fig)

    #save decision boundary for k=optimal (overlayed on training set)
    out_path_opt = join(plots_directory, f'part2b_k={optimal_n_neighbors}.png')
    try:
        fig = plot_decision_boundary(X_train, y_train, model_opt, title=f'Part2b: K={optimal_n_neighbors}')
        fig.savefig(out_path_opt)
        plt.close(fig)
    except Exception:
        fig, ax = plt.subplots()
        ax.scatter(X_train[:, 0], X_train[:, 1], c=y_train, edgecolors='k', s=40)
        ax.set_title(f'Part2b: K={optimal_n_neighbors} (fallback)')
        fig.savefig(out_path_opt)
        plt.close(fig)

    #save decision boundary for k=100 (overlayed on training set)
    out_path_100 = join(plots_directory, 'part2b_k=100.png')
    try:
        fig = plot_decision_boundary(X_train, y_train, model_k100, title='Part2b: K=100')
        fig.savefig(out_path_100)
        plt.close(fig)
    except Exception:
        fig, ax = plt.subplots()
        ax.scatter(X_train[:, 0], X_train[:, 1], c=y_train, edgecolors='k', s=40)
        ax.set_title('Part2b: K=100 (fallback)')
        fig.savefig(out_path_100)
        plt.close(fig)


def part2c(n_folds=10, min_n_neighbors=1, max_n_neighbors=100, random_seed=42):
    """Perform hyperparameter tuning for n_neighbors on the circle dataset using k-fold cross validation."""

    np.random.seed(random_seed)
    X_train, y_train, _, _, X_test, y_test = load_circle_dataset()

    optimal_n_neighbors = 0
    training_accuracy = 0
    validation_accuracy = 0
    testing_accuracy = 0

    mean_train_acc = []
    mean_val_acc = []

    kf = KFold(n_splits=n_folds, shuffle=False)
    for k in range(min_n_neighbors, max_n_neighbors + 1):
        fold_train_acc, fold_val_acc = [], []
        for train_idx, val_idx in kf.split(X_train):
            X_tr, X_val_fold = X_train[train_idx], X_train[val_idx]
            y_tr, y_val_fold = y_train[train_idx], y_train[val_idx]

            model = KNN(n_neighbors=k)
            model.train(X_tr, y_tr)
            fold_train_acc.append(np.mean(model.predict(X_tr) == y_tr))
            fold_val_acc.append(np.mean(model.predict(X_val_fold) == y_val_fold))

        mean_train_acc.append(np.mean(fold_train_acc))
        mean_val_acc.append(np.mean(fold_val_acc))

    mean_train_acc = np.array(mean_train_acc)
    mean_val_acc = np.array(mean_val_acc)

    max_val_acc = np.max(mean_val_acc)
    optimal_n_neighbors = int(np.max(np.where(mean_val_acc == max_val_acc)[0])) + 1
    if optimal_n_neighbors < 1:
        optimal_n_neighbors = 1

    model_opt = KNN(n_neighbors=optimal_n_neighbors)
    model_opt.train(X_train, y_train)
    testing_accuracy = np.mean(model_opt.predict(X_test) == y_test)
    training_accuracy = mean_train_acc[optimal_n_neighbors-1]
    validation_accuracy = mean_val_acc[optimal_n_neighbors-1]

    print(f'Part 2c - Optimal n_neighbors wth k-fold: {optimal_n_neighbors}')
    print(f'Part 2c - CV mean training accuracy: {np.round(training_accuracy,3)}')
    print(f'Part 2c - CV mean Validation accuracy: {np.round(validation_accuracy,3)}')
    print(f'Part 2c - Testing Accuracy (K={optimal_n_neighbors}): {np.round(testing_accuracy,3)}')

    ks = np.arange(min_n_neighbors, max_n_neighbors + 1)
    fig, ax = plt.subplots()
    ax.plot(ks, mean_train_acc, label='Mean Train Accuracy')
    ax.plot(ks, mean_val_acc, label='Mean Validation Accuracy')
    ax.set_xlabel('k (n_neighbors)')
    ax.set_ylabel('Accuracy')
    ax.set_title(f'Part 2c: {n_folds}-Fold CV Tuning')
    ax.legend()
    fig.savefig(join(plots_directory, 'part2c_hyperparameter_tuning_k_fold.png'))
    plt.close(fig)

    decision_path = join(plots_directory, 'part2c_decision_boundary_training.png')
    try:
        fig = plot_decision_boundary(X_train, y_train, model_opt, title=f'Part 2c: K={optimal_n_neighbors}')
        fig.savefig(decision_path)
        plt.close(fig)
    except Exception:
        fig, ax = plt.subplots()
        ax.scatter(X_train[:, 0], X_train[:, 1], c=y_train, edgecolors='k', s=40)
        ax.set_title(f'Part2c (fallback): K={optimal_n_neighbors}')
        fig.savefig(decision_path)
        plt.close(fig)


def part3a():
    """Show the imbalanced dataset and print label proportions."""

    X, y = load_imbalanced_dataset()
    proportion_class_0 = np.mean(y == 0)
    proportion_class_1 = np.mean(y == 1)

    fig, _ = plot_dataset(X, y, title='Part 3a: Imbalanced Dataset')
    fig.savefig(join(plots_directory, 'part3a_imbalanced_dataset.png'))
    plt.close(fig)

    print(f'Part 3a - Proportion Class 0: {np.round(proportion_class_0, 3)}')
    print(f'Part 3a - Proportion Class 1: {np.round(proportion_class_1, 3)}')


def part3b(n_neighbors=8):
    """Train a knn model on the imbalanced dataset with k=8 and save the plot."""

    X, y = load_imbalanced_dataset()
    model = KNN(n_neighbors=n_neighbors)
    model.train(X, y)
    y_pred = model.predict(X)

    accuracy = accuracy_score(y, y_pred)
    precision = precision_score(y, y_pred)
    recall = recall_score(y, y_pred)
    f1 = f1_score(y, y_pred)

    print(f'Part 3b - Accuracy: {np.round(accuracy,3)}')
    print(f'Part 3b - Precision: {np.round(precision,3)}')
    print(f'Part 3b - Recall: {np.round(recall,3)}')
    print(f'Part 3b - F1: {np.round(f1,3)}')

    fig, ax = plt.subplots()
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', edgecolor='k', s=40)
    ax.set_title(f"KNN Decision Surface (k={n_neighbors})")
    ax.set_xlabel("Feature 0")
    ax.set_ylabel("Feature 1")
    fig.savefig(join(plots_directory, 'part3b.png'))
    plt.close(fig)


if __name__ == '__main__':
    part1()
    part2a()
    part2b()
    part2c()
    part3a()
    part3b()
