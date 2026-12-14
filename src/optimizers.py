"""
optimizers.py  --  Member 4: Optimizer Development
Five optimizers implemented from scratch in NumPy.

Every optimizer shares the same interface:
    opt = Optimizer(lr=...)
    opt.step(params, grads)      # params, grads: dict name -> ndarray, updated IN PLACE

Notation: theta = parameter, g = gradient, eta = learning rate, P = #parameters.
Each update is O(P) time. Extra memory: SGD O(1), others O(P) (state arrays).
"""
import numpy as np


class Optimizer:
    def __init__(self, lr):
        self.lr = lr
        self.t = 0                      # step counter (used by Adam bias correction)

    def step(self, params, grads):
        self.t += 1
        for name in params:
            params[name] -= self._delta(name, grads[name])

    def _delta(self, name, g):          # returns the amount to SUBTRACT from theta
        raise NotImplementedError

    def _state(self, store, name, like):
        if name not in store:
            store[name] = np.zeros_like(like)
        return store[name]


class SGD(Optimizer):
    """theta <- theta - eta * g"""
    def _delta(self, name, g):
        return self.lr * g


class SGDMomentum(Optimizer):
    """v <- beta*v + (1-beta)*g ;  theta <- theta - eta*v   (EMA form, as in the group report)"""
    def __init__(self, lr, beta=0.9):
        super().__init__(lr)
        self.beta, self.v = beta, {}

    def _delta(self, name, g):
        v = self._state(self.v, name, g)
        v *= self.beta
        v += (1 - self.beta) * g
        return self.lr * v


class Adam(Optimizer):
    """m <- b1*m+(1-b1)g ; v <- b2*v+(1-b2)g^2 ; m^=m/(1-b1^t) ; v^=v/(1-b2^t)
       theta <- theta - eta*m^/(sqrt(v^)+eps)"""
    def __init__(self, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__(lr)
        self.b1, self.b2, self.eps = beta1, beta2, eps
        self.m, self.v = {}, {}

    def _delta(self, name, g):
        m = self._state(self.m, name, g)
        v = self._state(self.v, name, g)
        m *= self.b1;  m += (1 - self.b1) * g
        v *= self.b2;  v += (1 - self.b2) * g * g
        m_hat = m / (1 - self.b1 ** self.t)
        v_hat = v / (1 - self.b2 ** self.t)
        return self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class RMSprop(Optimizer):
    """s <- rho*s+(1-rho)g^2 ; theta <- theta - eta*g/(sqrt(s)+eps)"""
    def __init__(self, lr, rho=0.9, eps=1e-8):
        super().__init__(lr)
        self.rho, self.eps, self.s = rho, eps, {}

    def _delta(self, name, g):
        s = self._state(self.s, name, g)
        s *= self.rho
        s += (1 - self.rho) * g * g
        return self.lr * g / (np.sqrt(s) + self.eps)


class AdaGrad(Optimizer):
    """G <- G + g^2 ; theta <- theta - eta*g/(sqrt(G)+eps)"""
    def __init__(self, lr, eps=1e-8):
        super().__init__(lr)
        self.eps, self.G = eps, {}

    def _delta(self, name, g):
        G = self._state(self.G, name, g)
        G += g * g
        return self.lr * g / (np.sqrt(G) + self.eps)


OPTIMIZERS = {"SGD": SGD, "SGD+Momentum": SGDMomentum, "Adam": Adam,
              "RMSprop": RMSprop, "AdaGrad": AdaGrad}
