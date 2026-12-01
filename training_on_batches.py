from train_test_splitter import preparation_pipe
import random
import math
from engine import MLP,zero_grad,back_loop,change,cross_entropy
from matplotlib import pyplot as plt
import json
rand_seed=0
random.seed(rand_seed)



train,test=preparation_pipe('vulcan_gesture_data.csv',0.8)
nin=len(train[0][0])
nout=len(train[0][-1])
inner=16
model=MLP(nin,[inner,nout],'relu')
lr=0.1
init_lr=lr
decay=0.995
params=model.parameters()
batch_losses=[]
full_losses=[]
epoch_steps=[]
full_steps=[]      
eval_every=25     
steps=400
if __name__ == '__main__':
    with plt.ion():
        fig,ax=plt.subplots()
        hl, = ax.plot(epoch_steps, batch_losses,'co-',label="Batch loss",markersize=4)
        ax.set_xlabel('Loops')
        ax.set_ylabel('Loss')
        ax.set_ylim(0,1.2)
        ax.set_title("Batch Loss")
        ax.legend()                            

        fig2,ax2=plt.subplots()
        hl2, = ax2.plot(full_steps, full_losses,'mo-',label="Full train loss",markersize=4)
        ax2.set_xlabel('Loops')
        ax2.set_ylabel('Loss')
        ax2.set_ylim(0,1.2)
        ax2.set_title("Full Train_Data Loss")   
        ax2.legend()

        for step in range(steps):
            if step % eval_every == 0:  
                full_loss=sum(cross_entropy(model(x), y) for x, y in train) * (1 / len(train)) 
                full_steps.append(step)
                full_losses.append(full_loss.data)
                hl2.set_xdata(full_steps)
                hl2.set_ydata(full_losses)
                ax2.relim()
                ax2.autoscale(axis='x')

            epoch_steps.append(step)
            batch = random.sample(train, 32)
            zero_grad(params)
            loss = sum(cross_entropy(model(x), y) for x, y in batch) * (1 / len(batch))
            back_loop(loss)
            change(params, lr)
            print(step, loss.data)

            batch_losses.append(loss.data)
            hl.set_xdata(epoch_steps)
            hl.set_ydata(batch_losses)
            ax.relim()
            ax.autoscale(axis='x')
            plt.pause(0.1)        
            lr*=decay       

    weights=[p.data for p in params]
    with open(f'params_{nin}-{inner}-{nout}_lr{init_lr}_decay{decay}_seed{rand_seed}_{steps}steps.json','w') as f: 
        json.dump(weights,f)
    plt.show()