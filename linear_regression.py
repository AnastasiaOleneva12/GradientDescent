import numpy as np
import scipy as sp
from interfaces import LossFunction, LossFunctionClosedFormMixin, LinearRegressionInterface, AbstractOptimizer
from descents import AnalyticSolutionOptimizer
from typing import Dict, Type, Optional, Callable
from abc import abstractmethod, ABC



class MSELoss(LossFunction, LossFunctionClosedFormMixin):

    def __init__(self, analytic_solution_func: Callable[[np.ndarray, np.ndarray], np.ndarray] = None):

        if analytic_solution_func is None:
            self.analytic_solution_func = self._plain_analytic_solution
        else:
            self.analytic_solution_func = analytic_solution_func

        

    def loss(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:

        l = np.size(y)

        diff = np.dot(X, w) - y
        diff_transp = np.transpose(diff)
        mse = np.dot(diff_transp, diff)
        mse = 1/l * mse

        return mse


    def gradient(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
        l = np.size(y)

        X_transp = np.transpose(X)
        diff = np.dot(X, w) - y
        grad = np.dot(X_transp, diff)
        grad = 2/l * grad

        return grad

    def analytic_solution(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Возвращает решение по явной формуле (closed-form solution)

        X: np.ndarray, матрица регрессоров 
        y: np.ndarray, вектор таргета

        returns: np.ndarray, оптимальный по MSE вектор весов, вычисленный при помощи аналитического решения для данных X, y
        """
        # Функция-диспатчер в одну из истинных функций для вычисления решения по явной формуле (closed-form)
        # Необходима в связи c наличием интерфейса analytic_solution у любого лосса; 
        # self-injection даёт возможность выбирать, какое именно closed-form решение использовать


        return self.analytic_solution_func(X, y)
        
    
    @classmethod
    def _plain_analytic_solution(cls, X: np.ndarray, y: np.ndarray) -> np.ndarray:

        w = np.dot(np.transpose(X), X)
        w = np.dot(np.linalg.inv(w), np.transpose(X))
        w = np.dot(w, y)

        return w

    
    @classmethod
    def _svd_analytic_solution(cls, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        X: np.ndarray, матрица регрессоров 
        y: np.ndarray, вектор таргета

        returns: np.ndarray, вектор весов, вычисленный при помощи аналитического решения на SVD
        """
        n, d = X.shape
        k = min(n, d) - 1
        U, sigma, V_T = sp.sparse.linalg.svds(X, k=k, tol=0)

        idx = np.argsort(sigma)[::-1]
        sigma = sigma[idx]
        U = U[:, idx]
        V_T = V_T[idx, :]

        sigma_inv = np.zeros_like(sigma)
        sigma_inv[sigma > 1e-15] = 1 / sigma[sigma > 1e-15]
        sigma_plus = np.diag(sigma_inv)

        V = np.transpose(V_T)
        U_T = np.transpose(U)
        y = y.reshape(-1, 1)

        w = np.dot(V, sigma_plus)
        w = np.dot(w, U_T)
        w = np.dot(w, y)
        return w


class L2Regularization(LossFunction):

    def __init__(self, core_loss: LossFunction, mu_rate: float = 1.0,
                 analytic_solution_func: Callable[[np.ndarray, np.ndarray], np.ndarray] = None):
        self.core_loss = core_loss
        self.mu_rate = mu_rate
        self.analytic_solution_func = analytic_solution_func

        # analytic_solution_func is meant to be passed separately, 
        # as it is not linear to core solution

    def loss(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
        core_part = self.core_loss.loss(X, y, w)

        penalty_w = w.copy()
        penalty_w[0] = 0
        penalty_part = self.mu_rate / 2 * np.sum(penalty_w * penalty_w)

        return core_part + penalty_part

    def gradient(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:

        core_part = self.core_loss.gradient(X, y, w)
        penalty_part = self.mu_rate * w.copy()
        penalty_part[0] = 0

        return core_part + penalty_part

    def analytic_solution(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        if self.analytic_solution_func is None:
            raise NotImplementedError

        return self.analytic_solution_func(X, y)


class CustomLinearRegression(LinearRegressionInterface):
    def __init__(
        self,
        optimizer: AbstractOptimizer,
        # l2_coef: float = 0.0,
        loss_function: LossFunction = MSELoss()
    ):
        self.optimizer = optimizer
        self.optimizer.set_model(self)

        # self.l2_coef = l2_coef
        self.loss_function = loss_function
        self.loss_history = []
        self.w = None
        self.X_train = None
        self.y_train = None
        

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.w is None:
            raise ValueError("Model isn't fitted yet")

        return np.dot(X, self.w)

    def compute_gradients(self, X_batch: np.ndarray | None = None, y_batch: np.ndarray | None = None) -> np.ndarray:
        if self.w is None:
            raise ValueError("Model isn't fitted yet")

        if X_batch is None:
            X_batch = self.X_train

        if y_batch is None:
            y_batch = self.y_train

        return self.loss_function.gradient(X_batch, y_batch, self.w)


    def compute_loss(self, X_batch: np.ndarray | None = None, y_batch: np.ndarray | None = None) -> float:
        if self.w is None:
            raise ValueError("Model isn't fitted yet")

        if X_batch is None:
            X_batch = self.X_train

        if y_batch is None:
            y_batch = self.y_train

        return self.loss_function.loss(X_batch, y_batch, self.w)


    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.X_train = X
        self.y_train = y

        if self.w is None:
            self.w = np.zeros(X.shape[1], dtype=X.dtype)

        self.optimizer.iteration = 0

        self.optimizer.set_model(self)
        self.optimizer.optimize()

class LogCosh(LossFunction):
    def loss(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
        y_pred = np.dot(X, w)
        residual = y_pred - y

        abs_residual = np.abs(residual)
        losses = abs_residual + np.log1p(np.exp(-2 * abs_residual)) - np.log(2)

        return float(np.mean(losses))

    def gradient(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
        y_pred = np.dot(X, w)
        residual = y_pred - y

        n = X.shape[0]

        return np.dot(np.transpose(X), np.tanh(residual)) / n

    def analitic_solution(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        raise NotImplementedError

class HuberLoss(LossFunction):
    def __init__(self, delta: float = 1.0):
        self.delta = delta

    def loss(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
        y_pred = np.dot(X, w)
        residual = y_pred - y
        abs_residual = np.abs(residual)

        quadratic_part = 0.5 * residual ** 2
        linear_part = self.delta * (abs_residual - 0.5 * self.delta)

        losses = np.where(
            abs_residual <= self.delta,
            quadratic_part,
            linear_part
        )

        return float(np.mean(losses))

    def gradient(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
        y_pred = np.dot(X, w)
        residual = y_pred - y
        abs_residual = np.abs(residual)

        grad = np.where(
            abs_residual <= self.delta,
            residual,
            self.delta * np.sign(residual)
        )

        n = X.shape[0]

        return np.dot(np.transpose(X), grad) / n

    def analitic_solution(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        raise NotImplementedError
