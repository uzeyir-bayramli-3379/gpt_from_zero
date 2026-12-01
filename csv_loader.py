import csv
from collections import Counter

def load_csv(csv_name):
    with open(csv_name, newline='') as csvfile:
        reading=csv.reader(csvfile)
        next(reading)
        inps,lbls=[],[]
        for redditor in reading:
            inps.append(list(float(i) for i in redditor[:-1]))
            lbls.append(int(redditor[-1]))
    return inps , lbls

if __name__ == '__main__':
    name='vulcan_gesture_data.csv'
    xs,ys=load_csv(name)
    print(len(xs),len(ys),set(ys))
    print(len(xs[0]))
    print(type(xs[0][0]))
    print(Counter(ys))