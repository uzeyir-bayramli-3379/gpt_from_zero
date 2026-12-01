from csv_loader import load_csv

def groupment(xs,ys):
    uniq=sorted(set(ys))
    grouped={}
    for i in uniq:
        grouped[i]=[x for x,y in zip(xs,ys) if y == i]
    return grouped

def onehot(c,n):
    out=[0]*n
    out[c]=1
    return out
def splitting(grouped,train_part):
    train,test=[],[]
    idx = {c: i for i, c in enumerate(sorted(grouped))}
    for c in grouped:
        rows=grouped[c]
        border=int(len(rows)*train_part)
        train+=[(x,onehot(idx[c], len(grouped))) for x in rows[:border]]
        test+=[(x,onehot(idx[c], len(grouped))) for x in rows[border:]]
    return train,test

def preparation_pipe(csv_name,split_border):
    xs,ys=load_csv(csv_name)
    grouped=groupment(xs,ys)
    train,test=splitting(grouped,split_border)
    return train,test
if __name__ == '__main__':
    csv_name='vulcan_gesture_data.csv'
    xs,ys=load_csv(csv_name)
    grouped=groupment(xs,ys)
    train,test=splitting(grouped,0.8)
    print(len(train),len(test))
    print(train[0][-1],train[-1][-1])
