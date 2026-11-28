import math
import random


# ---- provided: the scalar autograd engine from micrograd (do not change) ----
class Value:
    def __init__(self, data, _children=(), _op=""):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, k):
        assert isinstance(k, (int, float)), "only int or float powers"
        out = Value(self.data ** k, (self,), f"**{k}")
        def _backward():
            self.grad += k * self.data ** (k - 1) * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")
        def _backward():
            self.grad += (1 - t ** 2) * out.grad
        out._backward = _backward
        return out

    def backward(self):
        topo, visited = [], set()
        def build(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)
        build(self)
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __radd__(self, other):
        return self + other

    def __rsub__(self, other):
        return other + (-self)

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self * other ** -1
# ---- end provided ----


class Neuron:
    def __init__(self, nin):
        self.w=[Value(random.uniform(-1,1)) for _ in range(nin)]
        self.b= Value(random.uniform(-1, 1))

    def __call__(self, x):
        z=sum(w_i*x_i for w_i,x_i in zip(self.w,x) )+self.b
        a=z.tanh()
        return a

    def parameters(self):
        return self.w +[self.b]


class Layer:
    def __init__(self, nin, nout):
        self.neurons=[Neuron(nin)for _ in range(nout)]
        

    def __call__(self, x):
        out=[neuron(x) for neuron in self.neurons]
        return out[0] if len(out)==1 else out

    def parameters(self):
        l=[]
        for neuron in self.neurons:
            l=l+neuron.parameters()
        return l 


class MLP:
    def __init__(self, nin, nouts):
        self.layers=[]
        for i in nouts: 
            self.layers.append(Layer(nin,i))
            nin=i

    def __call__(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)

            if i < len(self.layers) - 1 and isinstance(x, Value):
                x = [x]

        return x
    def parameters(self):
        l=[]
        for layer in self.layers:
            l=l+layer.parameters()
        return l 


def train(model, xs, ys, steps, lr):
    loss=[]
    for i in range(steps): 
        for p in model.parameters():
            p.grad = 0
        predictions=[model(x) for x in xs]
        L=sum((p-y_i)**2 for p,y_i in zip(predictions,ys))
        loss.append(float(L.data))
        L.backward() 
        for p in model.parameters(): 
            p.data -= lr * p.grad 
    return loss


    

