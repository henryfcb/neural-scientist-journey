"""
神经网络的诗意实现
====================

"代码如诗，算法如画"

这段代码展示了如何用优雅的软件工程实践实现一个神经网络。
每一个类、每一个函数都遵循单一职责原则，
如同乐章中的音符，各自独立又和谐统一。

Author: Claude
"""

from __future__ import annotations

import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Iterator, Protocol, runtime_checkable
from contextlib import contextmanager
from functools import wraps
import time


# ═══════════════════════════════════════════════════════════════════════════════
# 类型定义 - 让代码自己说话
# ═══════════════════════════════════════════════════════════════════════════════

Array = np.ndarray
LossFunction = Callable[[Array, Array], float]
ActivationFunction = Callable[[Array], Array]


@runtime_checkable
class Layer(Protocol):
    """层协议 - 定义神经网络层的行为契约"""
    def forward(self, x: Array) -> Array: ...
    def backward(self, grad: Array) -> Array: ...
    @property
    def parameters(self) -> Iterator[tuple[Array, Array]]: ...


# ═══════════════════════════════════════════════════════════════════════════════
# 激活函数 - 非线性的艺术
# ═══════════════════════════════════════════════════════════════════════════════

class Activation(ABC):
    """激活函数基类 - 模板方法模式"""

    @abstractmethod
    def __call__(self, x: Array) -> Array: ...

    @abstractmethod
    def gradient(self, x: Array) -> Array: ...


class ReLU(Activation):
    """ReLU激活 - 简单而强大"""

    def __call__(self, x: Array) -> Array:
        return np.maximum(0, x)

    def gradient(self, x: Array) -> Array:
        return (x > 0).astype(float)


class Sigmoid(Activation):
    """Sigmoid激活 - 平滑的概率曲线"""

    def __call__(self, x: Array) -> Array:
        # 数值稳定实现
        return np.where(
            x >= 0,
            1 / (1 + np.exp(-x)),
            np.exp(x) / (1 + np.exp(x))
        )

    def gradient(self, x: Array) -> Array:
        s = self(x)
        return s * (1 - s)


class Softmax(Activation):
    """Softmax激活 - 概率的归一化之美"""

    def __call__(self, x: Array) -> Array:
        # 数值稳定：减去最大值
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

    def gradient(self, x: Array) -> Array:
        # 通常与交叉熵损失联合使用，梯度在外部计算
        raise NotImplementedError("Use Softmax with CrossEntropyLoss")


# ═══════════════════════════════════════════════════════════════════════════════
# 神经网络层 - 积木的艺术
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Dense:
    """
    全连接层

    "矩阵乘法是神经网络的心跳"

    Attributes:
        in_features: 输入维度
        out_features: 输出维度
        activation: 激活函数
    """
    in_features: int
    out_features: int
    activation: Activation | None = None

    # 权重和偏置 (延迟初始化)
    _W: Array = field(default_factory=lambda: None, repr=False)  # type: ignore
    _b: Array = field(default_factory=lambda: None, repr=False)  # type: ignore

    # 梯度缓存
    _input: Array = field(default_factory=lambda: None, repr=False)  # type: ignore
    _dW: Array = field(default_factory=lambda: None, repr=False)  # type: ignore
    _db: Array = field(default_factory=lambda: None, repr=False)  # type: ignore

    def __post_init__(self):
        # Xavier/Glorot 初始化 - 保持梯度流动的平衡
        scale = np.sqrt(2.0 / (self.in_features + self.out_features))
        self._W = np.random.randn(self.in_features, self.out_features) * scale
        self._b = np.zeros(self.out_features)

    def forward(self, x: Array) -> Array:
        """前向传播: y = σ(Wx + b)"""
        self._input = x
        z = x @ self._W + self._b

        if self.activation:
            return self.activation(z)
        return z

    def backward(self, grad_output: Array) -> Array:
        """反向传播: 计算梯度并传递"""
        # 如果有激活函数，先计算激活梯度
        if self.activation:
            z = self._input @ self._W + self._b
            grad_output = grad_output * self.activation.gradient(z)

        # 计算参数梯度
        self._dW = self._input.T @ grad_output
        self._db = np.sum(grad_output, axis=0)

        # 传递梯度到上一层
        return grad_output @ self._W.T

    @property
    def parameters(self) -> Iterator[tuple[Array, Array]]:
        """返回参数和梯度的迭代器"""
        yield self._W, self._dW
        yield self._b, self._db


# ═══════════════════════════════════════════════════════════════════════════════
# 损失函数 - 学习的指引
# ═══════════════════════════════════════════════════════════════════════════════

class Loss(ABC):
    """损失函数基类"""

    @abstractmethod
    def __call__(self, y_pred: Array, y_true: Array) -> float: ...

    @abstractmethod
    def gradient(self, y_pred: Array, y_true: Array) -> Array: ...


class CrossEntropyLoss(Loss):
    """
    交叉熵损失

    "不确定性是知识的度量"
    H(p, q) = -Σ p(x) log(q(x))
    """

    def __call__(self, y_pred: Array, y_true: Array) -> float:
        # 数值稳定处理
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)

        if y_true.ndim == 1:
            # 标签形式
            return -np.mean(np.log(y_pred[np.arange(len(y_true)), y_true] + epsilon))
        else:
            # One-hot形式
            return -np.mean(np.sum(y_true * np.log(y_pred + epsilon), axis=1))

    def gradient(self, y_pred: Array, y_true: Array) -> Array:
        """交叉熵 + Softmax 的简化梯度"""
        if y_true.ndim == 1:
            y_one_hot = np.zeros_like(y_pred)
            y_one_hot[np.arange(len(y_true)), y_true] = 1
        else:
            y_one_hot = y_true

        return (y_pred - y_one_hot) / len(y_true)


class MSELoss(Loss):
    """均方误差损失"""

    def __call__(self, y_pred: Array, y_true: Array) -> float:
        return np.mean((y_pred - y_true) ** 2)

    def gradient(self, y_pred: Array, y_true: Array) -> Array:
        return 2 * (y_pred - y_true) / len(y_true)


# ═══════════════════════════════════════════════════════════════════════════════
# 优化器 - 梯度的舞蹈
# ═══════════════════════════════════════════════════════════════════════════════

class Optimizer(ABC):
    """优化器基类 - 策略模式"""

    def __init__(self, learning_rate: float = 0.01):
        self.lr = learning_rate

    @abstractmethod
    def step(self, params: Iterator[tuple[Array, Array]]) -> None: ...


class SGD(Optimizer):
    """随机梯度下降 - 最简单却最可靠"""

    def step(self, params: Iterator[tuple[Array, Array]]) -> None:
        for param, grad in params:
            param -= self.lr * grad


class Adam(Optimizer):
    """
    Adam优化器 - 自适应学习率的魔法

    组合了动量(Momentum)和RMSprop的优点
    """

    def __init__(self, learning_rate: float = 0.001,
                 beta1: float = 0.9, beta2: float = 0.999,
                 epsilon: float = 1e-8):
        super().__init__(learning_rate)
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self._m: dict[int, Array] = {}  # 一阶矩
        self._v: dict[int, Array] = {}  # 二阶矩
        self._t = 0  # 时间步

    def step(self, params: Iterator[tuple[Array, Array]]) -> None:
        self._t += 1

        for i, (param, grad) in enumerate(params):
            # 初始化矩估计
            if i not in self._m:
                self._m[i] = np.zeros_like(param)
                self._v[i] = np.zeros_like(param)

            # 更新矩估计
            self._m[i] = self.beta1 * self._m[i] + (1 - self.beta1) * grad
            self._v[i] = self.beta2 * self._v[i] + (1 - self.beta2) * grad ** 2

            # 偏差修正
            m_hat = self._m[i] / (1 - self.beta1 ** self._t)
            v_hat = self._v[i] / (1 - self.beta2 ** self._t)

            # 更新参数
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.epsilon)


# ═══════════════════════════════════════════════════════════════════════════════
# 神经网络模型 - 组件的交响乐
# ═══════════════════════════════════════════════════════════════════════════════

class NeuralNetwork:
    """
    神经网络容器

    "组合优于继承" - 组装层、损失、优化器成为一个完整的系统
    """

    def __init__(self, layers: list[Dense], loss: Loss, optimizer: Optimizer):
        self.layers = layers
        self.loss_fn = loss
        self.optimizer = optimizer

        # 训练历史
        self.history: dict[str, list[float]] = {'loss': [], 'accuracy': []}

    def forward(self, x: Array) -> Array:
        """前向传播: 数据流经所有层"""
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, loss_grad: Array) -> None:
        """反向传播: 梯度逆流而上"""
        grad = loss_grad
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def _collect_parameters(self) -> Iterator[tuple[Array, Array]]:
        """收集所有层的参数"""
        for layer in self.layers:
            yield from layer.parameters

    def fit(self, X: Array, y: Array, epochs: int,
            batch_size: int = 32, verbose: bool = True) -> NeuralNetwork:
        """
        训练模型

        返回self以支持链式调用
        """
        n_samples = len(X)

        for epoch in range(epochs):
            # 打乱数据
            indices = np.random.permutation(n_samples)
            X_shuffled, y_shuffled = X[indices], y[indices]

            epoch_loss = 0.0
            n_batches = 0

            # 小批量训练
            for start in range(0, n_samples, batch_size):
                end = start + batch_size
                X_batch, y_batch = X_shuffled[start:end], y_shuffled[start:end]

                # 前向传播
                y_pred = self.forward(X_batch)

                # 计算损失
                loss = self.loss_fn(y_pred, y_batch)
                epoch_loss += loss

                # 反向传播
                loss_grad = self.loss_fn.gradient(y_pred, y_batch)
                self.backward(loss_grad)

                # 更新参数
                self.optimizer.step(self._collect_parameters())

                n_batches += 1

            # 记录历史
            avg_loss = epoch_loss / n_batches
            self.history['loss'].append(avg_loss)

            if verbose and (epoch + 1) % 10 == 0:
                accuracy = self.evaluate(X, y)
                self.history['accuracy'].append(accuracy)
                print(f"Epoch {epoch + 1:4d} | Loss: {avg_loss:.4f} | Acc: {accuracy:.2%}")

        return self  # 链式调用

    def predict(self, X: Array) -> Array:
        """预测"""
        return self.forward(X)

    def evaluate(self, X: Array, y: Array) -> float:
        """评估准确率"""
        y_pred = self.predict(X)
        predictions = np.argmax(y_pred, axis=1)
        if y.ndim == 1:
            return np.mean(predictions == y)
        else:
            return np.mean(predictions == np.argmax(y, axis=1))


# ═══════════════════════════════════════════════════════════════════════════════
# 装饰器 - 代码的装饰艺术
# ═══════════════════════════════════════════════════════════════════════════════

def timeit(func: Callable) -> Callable:
    """计时装饰器 - 度量时间的流逝"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        print(f"⏱ {func.__name__} took {elapsed:.4f}s")
        return result
    return wrapper


def validate_input(func: Callable) -> Callable:
    """输入验证装饰器 - 防御式编程"""
    @wraps(func)
    def wrapper(self, X: Array, *args, **kwargs):
        if not isinstance(X, np.ndarray):
            raise TypeError(f"Expected numpy array, got {type(X)}")
        if X.size == 0:
            raise ValueError("Input array is empty")
        return func(self, X, *args, **kwargs)
    return wrapper


# ═══════════════════════════════════════════════════════════════════════════════
# 上下文管理器 - 资源管理的优雅
# ═══════════════════════════════════════════════════════════════════════════════

class TrainingSession:
    """训练会话上下文管理器"""

    def __init__(self, model: NeuralNetwork, name: str = "Training"):
        self.model = model
        self.name = name
        self._start_time = 0

    def __enter__(self) -> NeuralNetwork:
        print(f"\n{'='*50}")
        print(f"🚀 {self.name} started")
        print(f"{'='*50}")
        self._start_time = time.time()
        return self.model

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = time.time() - self._start_time
        print(f"\n{'='*50}")
        print(f"✅ {self.name} completed in {elapsed:.2f}s")
        print(f"{'='*50}\n")


@contextmanager
def random_seed(seed: int):
    """随机种子上下文管理器 - 可复现的实验"""
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


# ═══════════════════════════════════════════════════════════════════════════════
# 演示 - 理论付诸实践
# ═══════════════════════════════════════════════════════════════════════════════

@timeit
def demo_mnist_classification():
    """
    演示: 手写数字分类

    展示如何用简洁的API构建、训练、评估一个神经网络
    """

    # 生成模拟数据 (实际使用时替换为真实MNIST)
    print("📊 Preparing synthetic dataset...")
    np.random.seed(42)

    n_samples = 1000
    n_features = 64  # 8x8 图像
    n_classes = 10

    X = np.random.randn(n_samples, n_features)
    y = np.random.randint(0, n_classes, n_samples)

    # 划分训练/测试集
    split = int(0.8 * n_samples)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # 构建模型 - 声明式的优雅
    print("\n🔧 Building model...")

    model = NeuralNetwork(
        layers=[
            Dense(64, 128, activation=ReLU()),
            Dense(128, 64, activation=ReLU()),
            Dense(64, 10, activation=Softmax()),
        ],
        loss=CrossEntropyLoss(),
        optimizer=Adam(learning_rate=0.01)
    )

    # 训练 - 上下文管理器的使用
    with TrainingSession(model, "MNIST Training"):
        model.fit(X_train, y_train, epochs=100, batch_size=32)

    # 评估
    test_accuracy = model.evaluate(X_test, y_test)
    print(f"📈 Test Accuracy: {test_accuracy:.2%}")

    return model


def demo_regression():
    """演示: 回归问题"""

    print("\n" + "="*50)
    print("📈 Regression Demo: Learning Sine Function")
    print("="*50)

    # 生成数据: y = sin(x) + noise
    X = np.linspace(-np.pi, np.pi, 200).reshape(-1, 1)
    y = np.sin(X) + np.random.randn(200, 1) * 0.1

    # 构建回归模型
    model = NeuralNetwork(
        layers=[
            Dense(1, 20, activation=ReLU()),
            Dense(20, 20, activation=ReLU()),
            Dense(20, 1),  # 回归: 无激活函数
        ],
        loss=MSELoss(),
        optimizer=Adam(learning_rate=0.01)
    )

    with random_seed(42):
        model.fit(X, y, epochs=200, verbose=False)

    # 预测
    y_pred = model.predict(X)
    mse = np.mean((y_pred - y) ** 2)
    print(f"MSE: {mse:.6f}")


# ═══════════════════════════════════════════════════════════════════════════════
# 主程序入口
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║           神经网络的诗意实现 - Neural Art                     ║
    ║                                                              ║
    ║   "代码如诗，算法如画"                                        ║
    ║                                                              ║
    ║   这段代码展示了:                                             ║
    ║   • 面向对象设计 (OOP)                                       ║
    ║   • 设计模式 (Strategy, Template, Builder)                   ║
    ║   • 类型注解 (Type Hints)                                    ║
    ║   • 装饰器 (Decorators)                                      ║
    ║   • 上下文管理器 (Context Managers)                          ║
    ║   • 数据类 (Dataclasses)                                     ║
    ║   • 协议 (Protocol)                                          ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
    """)

    # 运行演示
    model = demo_mnist_classification()
    demo_regression()

    print("\n🎉 All demos completed!")
