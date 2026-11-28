import random
import math
from engine import MLP,zero_grad,back_loop,change,cross_entropy
random.seed(0)

#----------- CROSS ENTROPY TRAINING LOOP -----------------

model=MLP(2,[4,3],'tanh')
params=model.parameters()
xs = [[ 0.0,  1.0], [ 0.2,  0.8], [-0.1,  0.9],
      [-1.0, -0.5], [-0.8, -0.7], [-0.9, -0.4],
      [ 1.0, -0.5], [ 0.8, -0.6], [ 0.9, -0.3]] 

ys = [[1,0,0]]*3 + [[0,1,0]]*3 + [[0,0,1]]*3

def train():
    for _ in range(300):
        zero_grad(params)
        loss = sum(cross_entropy(model(x), y) for x, y in zip(xs, ys)) * (1 / len(xs))
        back_loop(loss)
        print(loss.data)
        change(params,0.1)
    for x,y in zip(xs,ys):
        z = model(x)
        m = max(v.data for v in z)
        e = [math.exp(v.data - m) for v in z]
        p = [ei / sum(e) for ei in e]
        pred = p.index(max(p))
        print(x, "target:", y.index(1), "pred:", pred, "p:", [round(pi, 3) for pi in p])

if __name__ == "__main__":
    train()
