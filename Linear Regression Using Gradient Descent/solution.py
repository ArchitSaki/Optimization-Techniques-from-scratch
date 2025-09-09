import numpy as np
def linear_regression_gradient_descent(X: np.ndarray, y: np.ndarray, alpha: float, iterations: int) -> np.ndarray:
    def pred(X, w):
        pred = []
        for row in X:
            p = 0
            for j in range(len(w)):
                p += w[j] * row[j]
            pred.append(p)
        return pred

    def gradient(X, y, pred):
        m = len(y)
        n = len(X[0])
        dw = []
        for i in range(n):
            dw_i = sum((pred[j] - y[j]) * X[j][i] for j in range(m)) / m
            dw.append(dw_i)
        return dw

    n = len(X[0])
    weights = [0.0] * n
    for _ in range(iterations):
        y_pred = pred(X, weights)
        dw = gradient(X, y, y_pred)
        weights = [weights[j] - alpha * dw[j] for j in range(n)]

    return np.round(weights, 4)

    m, n = X.shape
    weights = np.zeros(n)

    for _ in range(iterations):
        y_pred = X.dot(weights)

        dw = (1/m) * X.T.dot(y_pred - y)

        weights -= alpha * dw

    return np.round(weights, 4)
	
