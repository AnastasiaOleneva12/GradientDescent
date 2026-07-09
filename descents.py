import numpy as np
from abc import ABC, abstractmethod
from interfaces import LearningRateSchedule, AbstractOptimizer, LinearRegressionInterface


# ===== Learning Rate Schedules =====
class ConstantLR(LearningRateSchedule):
    def __init__(self, lr: float):
        self.lr = lr

    def get_lr(self, iteration: int) -> float:
        return self.lr


class TimeDecayLR(LearningRateSchedule):
    def __init__(self, lambda_: float = 1.0):
        self.s0 = 1
        self.p = 0.5
        self.lambda_ = lambda_

    def get_lr(self, iteration: int) -> float:
        lr = self.lambda_ * (self.s0 / (self.s0 + iteration)) ** self.p
        return lr


# ===== Base Optimizer =====
class BaseDescent(AbstractOptimizer, ABC):
    """
    Оптимизатор, имплементирующий градиентный спуск.
    Ответственен только за имплементацию общего алгоритма спуска.
    Все его составные части (learning rate, loss function+regularization) находятся вне зоны ответственности этого класса (см. Single Responsibility Principle).
    """
    def __init__(self, 
                 lr_schedule: LearningRateSchedule = TimeDecayLR(), 
                 tolerance: float = 1e-6,
                 max_iter: int = 1000
                ):
        self.lr_schedule = lr_schedule
        self.tolerance = tolerance
        self.max_iter = max_iter

        self.iteration = 0
        self.model: LinearRegressionInterface = None

    @abstractmethod
    def _update_weights(self) -> np.ndarray:
        """
        Вычисляет обновление согласно конкретному алгоритму и обновляет веса модели, перезаписывая её атрибут.
        Не имеет прямого доступа к вычислению градиента в точке, для подсчета вызывает model.compute_gradients.

        returns: np.ndarray, w_{k+1} - w_k
        """
        pass

    def _step(self) -> np.ndarray:
        """
        Проводит один полный шаг интеративного алгоритма градиентного спуска

        returns: np.ndarray, w_{k+1} - w_k
        """
        delta = self._update_weights()
        self.iteration += 1
        return delta

    def optimize(self) -> None:
        loss_history = []

        loss_history.append(float(self.model.compute_loss()))

        while self.iteration < self.max_iter:
            delta = self._step()

            loss_history.append(float(self.model.compute_loss()))

            if float(np.sum(delta * delta)) < self.tolerance:
                break

            if np.isnan(delta).any():
                break

        self.model.loss_history = loss_history


# ===== Specific Optimizers =====
class VanillaGradientDescent(BaseDescent):
    def _update_weights(self) -> np.ndarray:
        X_train = self.model.X_train
        y_train = self.model.y_train

        lr = self.lr_schedule.get_lr(self.iteration)

        gradient = self.model.compute_gradients(X_train, y_train)

        delta = -lr * gradient
        self.model.w = self.model.w + delta

        return delta


class StochasticGradientDescent(BaseDescent):
    def __init__(self, *args, batch_size=32, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_size = batch_size

    def _update_weights(self) -> np.ndarray:
        X_train = self.model.X_train
        y_train = self.model.y_train

        n = X_train.shape[0]
        b_s = min(self.batch_size, n)

        idx = np.random.randint(0, n, size=b_s)

        X_batch = X_train[idx]
        y_batch = y_train[idx]

        lr = self.lr_schedule.get_lr(self.iteration)

        gradient = self.model.compute_gradients(X_batch, y_batch)

        delta = -lr * gradient
        self.model.w = self.model.w + delta

        return delta

class SAGDescent(BaseDescent):
    def __init__(self, *args, batch_size=32, **kwargs):
        super().__init__(*args, **kwargs)
        self.grad_memory = None
        self.grad_sum = None
        self.batch_size = batch_size

    def _update_weights(self) -> np.ndarray:
        # TODO: реализовать SAG
        X_train = self.model.X_train
        y_train = self.model.y_train
        num_objects, num_features = X_train.shape

        if self.grad_memory is None:
            ...
            # TODO: инициализировать хранилища при первом вызове 

        # TODO: реализовать SAG
        raise NotImplementedError()


class MomentumDescent(BaseDescent):
    def __init__(self,  *args, beta=0.9, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta = beta
        self.velocity = None

    def _update_weights(self) -> np.ndarray:
        if self.velocity is None:
            self.velocity = np.zeros_like(self.model.w)

        X_train = self.model.X_train
        y_train = self.model.y_train

        lr = self.lr_schedule.get_lr(self.iteration)

        gradient = self.model.compute_gradients(X_train, y_train)

        self.velocity = self.beta * self.velocity - lr * gradient
        delta = self.velocity
        self.model.w = self.model.w + delta

        return delta


class Adam(BaseDescent):
    def __init__(self, *args, beta1=0.9, beta2=0.999, eps=1e-8, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = None
        self.v = None

    def _update_weights(self) -> np.ndarray:
        X_train = self.model.X_train
        y_train = self.model.y_train

        lr = self.lr_schedule.get_lr(self.iteration)

        gradient = self.model.compute_gradients(X_train, y_train)

        if self.m is None:
            self.m = np.zeros_like(self.model.w)
        if self.v is None:
            self.v = np.zeros_like(self.model.w)

        t = self.iteration + 1

        self.m = self.beta1 * self.m + (1 - self.beta1) * gradient

        self.v = self.beta2 * self.v + (1 - self.beta2) * (gradient * gradient)

        m_hat = self.m / (1 - self.beta1 ** t)

        v_hat = self.v / (1 - self.beta2 ** t)

        delta = -lr * m_hat / (np.sqrt(v_hat) + self.eps)
        self.model.w = self.model.w + delta

        return delta


# ===== Non-iterative Algorithms ====
class AnalyticSolutionOptimizer(AbstractOptimizer):
    def __init__(self):
        self.model = None
    

    def optimize(self) -> None:

        X_train = self.model.X_train
        y_train = self.model.y_train

        self.model.w = self.model.loss_function.analytic_solution(X_train, y_train)

