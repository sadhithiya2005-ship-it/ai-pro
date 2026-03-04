import math

# -----------------------
# BASIC STATISTICS
# -----------------------

def mean(data):
    return sum(data) / len(data)

def variance(data):
    m = mean(data)
    return sum((x - m)**2 for x in data) / len(data)

def std_dev(data):
    return math.sqrt(variance(data))

def covariance(x, y):
    m1 = mean(x)
    m2 = mean(y)
    return sum((x[i] - m1) * (y[i] - m2) for i in range(len(x))) / len(x)

def correlation(x, y):
    return covariance(x, y) / (std_dev(x) * std_dev(y))

def z_score(value, data):
    return (value - mean(data)) / std_dev(data)

def minmax(data):
    low = min(data)
    high = max(data)
    return [(x - low) / (high - low) for x in data]


# -----------------------
# PROBABILITY
# -----------------------

def probability(fav, total):
    return fav / total

def bayes(pA, pB_given_A, pB):
    return (pB_given_A * pA) / pB


# -----------------------
# MATRIX FUNCTIONS
# -----------------------

def mat_mul(A, B):
    result = []
    for i in range(len(A)):
        row = []
        for j in range(len(B[0])):
            s = 0
            for k in range(len(B)):
                s += A[i][k] * B[k][j]
            row.append(s)
        result.append(row)
    return result

def transpose(A):
    return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]

def det2(A):
    return A[0][0]*A[1][1] - A[0][1]*A[1][0]


# -----------------------
# REGRESSION
# -----------------------

def predict(x, b0, b1):
    return b0 + b1 * x

def mse(actual, predicted):
    return sum((actual[i] - predicted[i])**2 for i in range(len(actual))) / len(actual)


# -----------------------
# ML METRICS
# -----------------------

def accuracy(tp, tn, fp, fn):
    return (tp + tn) / (tp + tn + fp + fn)

def precision(tp, fp):
    return tp / (tp + fp)

def recall(tp, fn):
    return tp / (tp + fn)

def f1(tp, fp, fn):
    p = precision(tp, fp)
    r = recall(tp, fn)
    return 2 * (p * r) / (p + r)


# -----------------------
# EXAMPLE USAGE
# -----------------------

data = [10, 20, 30, 40, 50]
x = [1, 2, 3, 4, 5]
y = [2, 4, 6, 8, 10]

print("Mean:", mean(data))
print("Variance:", variance(data))
print("Standard Deviation:", std_dev(data))
print("Covariance:", covariance(x, y))
print("Correlation:", correlation(x, y))
print("Z-Score (30):", z_score(30, data))
print("Min-Max:", minmax(data))

print("Probability:", probability(3, 10))
print("Bayes:", bayes(0.5, 0.8, 0.6))

A = [[1, 2], [3, 4]]
B = [[5, 6], [7, 8]]

print("Matrix Multiply:", mat_mul(A, B))
print("Determinant:", det2(A))
print("Transpose:", transpose(A))

y_pred = [predict(i, 1, 2) for i in x]
print("Predicted:", y_pred)
print("MSE:", mse(y, y_pred))

print("Accuracy:", accuracy(50, 40, 5, 5))
print("Precision:", precision(50, 5))
print("Recall:", recall(50, 5))
print("F1 Score:", f1(50, 5, 5))