import json
from engine import MLP
from csv_loader import load_csv
def load_model(model_name,layer_sizes,act):
    with open(model_name,'r') as f:
        weights=json.load(f)
    model=MLP(layer_sizes[0],layer_sizes[1:],act)
    params=model.parameters()
    assert len(params)==len(weights) , f"file has {len(weights)} parameters but the model size is {layer_sizes} so it should take {len(params)}"
    for i , p in enumerate(params) :
        p.data=weights[i]
    return model
     
def metric(mtx):
    class_ftp={}
    for i in range(len(mtx)):
        tp=mtx[i][i]
        fn=sum(mtx[i])-tp
        fp=sum(mtx[j][i] for j in range(len(mtx)))-tp
        tn=sum(sum(m) for m in mtx)-(tp+fn+fp)
        class_ftp[i]={'tp':tp,'fn':fn,'fp':fp,'tn':tn}
    return class_ftp
def loop_over(confs,score):
    return [score(confs,cls) for cls in range(len(confs))]
def prec(confs,cls):
        row=confs[cls]
        if row['tp']+row['fp'] == 0:
            print(f'precision score for class {cls} is undefined ; reporting 0')
            return 0 
        return row['tp']/(row['tp']+row['fp'])*100
def rec(confs,cls):
        row=confs[cls]
        if row['tp']+row['fn'] == 0:
            print(f'recall score for class {cls} is undefined ; reporting nan')
            return float('nan')
        return row['tp']/(row['tp']+row['fn'])*100
def formula_1(confs,cls):
        prc=prec(confs,cls)
        rc=rec(confs,cls)
        if prc+rc == 0:
            print(f'f1 score for class {cls} is undefined ; reporting 0')
            return 0 
        return 2*prc*rc/(prc+rc)
def acc(mtx):
    correct,total=sum(a[i] for i,a in enumerate(mtx)),sum(sum(i) for i in mtx)
    acc=correct/total*100
    return acc

if __name__ == '__main__':
    path='params_63-16-3_lr0.1_decay0.995_seed0_400steps.json'
    size=[63,16,3]
    act='relu'
    model=load_model(path,size,act)
    data,true=load_csv('test_camera.csv')
    matrix=[[0 for _ in range(size[-1])] for _ in range(size[-1])]
    for i,ipt in enumerate(data):
        logits=[lg.data for lg in model(ipt)]
        matrix[true[i]][logits.index(max(logits))]+=1
    print(matrix)
    mercedes=metric(matrix)
    print(prec(mercedes,0))
    print(rec(mercedes,1))
    print(formula_1(mercedes,2))
    print(loop_over(mercedes,prec))
    print(loop_over(mercedes,rec))
    print(loop_over(mercedes,formula_1))
