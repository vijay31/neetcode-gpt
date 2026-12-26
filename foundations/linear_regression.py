import numpy as np
from numpy.typing import NDArray

class Solution:

    def get_model_prediction(self, X: NDArray[np.float64], weights: NDArray[np.float64]) -> NDArray[np.float64]:
        # X is (n, m), weights is (m,) -> return (n,) predictions
        # Round to 5 decimal places
        logits = X @ weights
        return np.round(logits, 5)

    def get_error(self, model_prediction: NDArray[np.float64], ground_truth: NDArray[np.float64]) -> float:
        # Compute mean squared error between predictions and ground truth
        # Round to 5 decimal places
        # loss = sum((yout - ygt)**2 for ygt, yout in zip(ground_truth, model_prediction))/len(model_prediction)
        loss = [(yout - ygt)**2 for ygt, yout in zip(ground_truth, model_prediction)]
        return np.round(np.mean(loss), 5)
