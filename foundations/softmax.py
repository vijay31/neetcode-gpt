import numpy as np
from numpy.typing import NDArray


class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array of logits
        # Hint: subtract max(z) for numerical stability before computing exp
        # return np.round(your_answer, 4)
        maximum = max(z)
        softmax = []
        for n in z:
            softmax.append(math.exp(n-maximum))
        
        total = sum(softmax)
        for i in range(len(softmax)):
            softmax[i] = np.round(softmax[i]/total, 4)
        return softmax

