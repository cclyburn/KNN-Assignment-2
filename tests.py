from utils import euclidean_distance, precision_score, recall_score, f1_score, load_circle_dataset
from knn import KNN
import numpy as np


def test_euclidean_distance():

	"""
	tests euclidean distance function

	"""

	print('------------------------')
	print('Test Euclidean Distance')
	print('------------------------')

	X1, x1 = np.array([[1,2,3], [4,5,6]]), np.array([2,4,5])
	X2, x2 = np.array([[-3, 4], [1,2], [8, 9]]), np.array([1,2])

	test_cases = [
		[[X1, x1], np.array([3,2.449])],
		[[X2, x2], np.array([4.472, 0, 9.899])]
	]

	for test_number, (k, v) in enumerate(test_cases, start=1):
		result = np.round(euclidean_distance(*k),3)
		if v.tolist() != result.tolist():
			print(f'Case {test_number}: FAILED')
			print(f'Expected {v} but got {result}')
		else:
			print(f'Case {test_number}: passed')

	print()


def test_precision_score():

	"""
	tests precision score function

	"""

	print('---------------------')
	print('Test Precision Score')
	print('----------------------')

	test_cases = [
		[[np.array([1,0,1,1]), np.array([1,0,0,1])], 1],
		[[np.array([0,0,0,1,1,0,1]), np.array([1,1,0,1,1,1,1])], .5]
	]

	for test_number, (k, v) in enumerate(test_cases, start=1):
		result = np.round(precision_score(*k),3)
		if v != result:
			print(f'Case {test_number}: FAILED')
			print(f'Expected {v} but got {result}')
		else:
			print(f'Case {test_number}: passed')

	print()


def test_recall_score():

	"""
	tests recall score function

	"""

	print('------------------')
	print('Test Recall Score')
	print('------------------')

	test_cases = [
		[[np.array([1,0,1,1]), np.array([1,0,0,1])], .667],
		[[np.array([0,0,0,1,1,0,1]), np.array([1,1,0,1,1,1,1])], 1]
	]

	for test_number, (k, v) in enumerate(test_cases, start=1):
		result = np.round(recall_score(*k),3)
		if v != result:
			print(f'Case {test_number}: FAILED')
			print(f'Expected {v} but got {result}')
		else:
			print(f'Case {test_number}: passed')

	print()


def test_f1_score():

	"""
	tests recall score function

	"""

	print('-------------')
	print('Test F1 Score')
	print('-------------')

	test_cases = [
		[[np.array([1,0,1,1]), np.array([1,0,0,1])], .8],
		[[np.array([0,0,0,1,1,0,1]), np.array([1,1,0,1,1,1,1])], .667]
	]

	for test_number, (k, v) in enumerate(test_cases, start=1):
		result = np.round(f1_score(*k),3)
		if v != result:
			print(f'Case {test_number}: FAILED')
			print(f'Expected {v} but got {result}')
		else:
			print(f'Case {test_number}: passed')

	print()


def test_knn_predict():

	"""
	tests knn predict

	"""

	print('----------------')
	print('Test KNN Predict')
	print('----------------')

	#train knn and predict
	X_train, y_train, X_val, y_val, X_test, y_test = load_circle_dataset()
	knn = KNN(n_neighbors=5)
	knn.train(X_train, y_train)


	test_cases = [
		[None, [0, 1, 0, 0, 1, 1, 1, 1, 0, 1]],
	]

	for test_number, (k, v) in enumerate(test_cases, start=1):
		result = knn.predict(X_test[:10]).tolist()
		if v != result:
			print(f'Case {test_number}: FAILED')
			print(f'Expected {v} but got {result}')
		else:
			print(f'Case {test_number}: passed')

	print()



def run_tests():

	"""
	runs all tests

	"""

	print('')
	print('#############')
	print('Run All Tests')
	print('#############')
	print('')

	test_euclidean_distance()
	test_precision_score()
	test_recall_score()
	test_f1_score()
	test_knn_predict()



if __name__ == '__main__':

	run_tests()




