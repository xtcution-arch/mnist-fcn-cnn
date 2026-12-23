"""Independent NumPy check on synthetic seven-segment digits. No MNIST scores."""
import numpy as np
# Each conv specifies output channels and kernel size. No padding.
MODELS = {
    'FCN': [('flat',), ('linear',100), ('relu',), ('linear',100), ('relu',),
            ('linear',50), ('relu',), ('linear',10)],
    'CNN': [('conv',6,5), ('relu',), ('pool',), ('conv',16,5), ('relu',),
            ('pool',), ('conv',32,3), ('relu',), ('flat',),
            ('linear',120), ('relu',), ('linear',10)]
}



def digits():
    boxes = [(3,6,7,21),(5,14,19,22),(14,23,19,22),(22,25,7,21),
             (14,23,6,9),(5,14,6,9),(12,15,7,21)]
    x = np.zeros((10,1,28,28), dtype=np.float32)
    for i, code in enumerate(['012345','12','01643','01623','5612','05623',
                              '056423','012','0123456','012356']):
        for c in code:
            a,b,d,e = boxes[int(c)]
            x[i,0,a:b,d:e] = 1
    return x


def step(x, spec, weights, rng):
    tape = []
    for i, (op,*args) in enumerate(spec):
        shape = x.shape
        if op == 'flat':
            x = x.reshape(len(x),-1)
            tape.append((op,shape))
        elif op == 'relu':
            tape.append((op,x>0))
            x = np.maximum(x,0)
        elif op == 'pool':
            n,c,h,w = shape
            grid = x.reshape(n,c,h//2,2,w//2,2).transpose(0,1,2,4,3,5).reshape(n,c,h//2,w//2,4)
            tape.append((op,shape,grid.argmax(-1)))
            x = grid.max(-1)
        else:
            if op == 'conv':
                k = args[1]
                cols = np.lib.stride_tricks.sliding_window_view(x,(k,k),axis=(2,3))
                n,c,h,w,_,_ = cols.shape
                x = cols.transpose(0,2,3,1,4,5).reshape(n*h*w,-1)
            if i not in weights:
                weights[i] = (rng.normal(0,(2/x.shape[1])**0.5,(x.shape[1],args[0])).astype('f'),
                              np.zeros(args[0],'f'))
            W,bias = weights[i]
            tape.append((op,shape,x,W,bias,args))
            x = x@W+bias
            if op == 'conv':
                x = x.reshape(n,h,w,-1).transpose(0,3,1,2)
    assert x.shape == (10,10)
    p = np.exp(x-x.max(1,keepdims=True))
    p /= p.sum(1,keepdims=True)
    loss = -np.log(p.diagonal()).mean()
    pred = p.argmax(1)
    g = (p-np.eye(10,dtype='f'))/10
    for op,*data in reversed(tape):
        if op == 'relu':
            g *= data[0]
        elif op == 'flat':
            g = g.reshape(data[0])
        elif op == 'pool':
            shape, idx = data
            grid = (idx[...,None]==np.arange(4))*g[...,None]
            g = grid.reshape(*g.shape,2,2).transpose(0,1,2,4,3,5).reshape(shape)
        else:
            shape, a, W, bias, args = data
            if op == 'conv':
                n,co,h,w = g.shape
                g = g.transpose(0,2,3,1).reshape(-1,co)
            prev = g@W.T
            W -= 0.01*(a.T@g)
            bias -= 0.01*g.sum(0)
            g = prev
            if op == 'conv':
                k = args[1]
                patches = prev.reshape(n,h,w,shape[1],k,k).transpose(0,3,1,2,4,5)
                g = np.zeros(shape,'f')
                for r in range(k):
                    for s in range(k):
                        g[:,:,r:r+h,s:s+w] += patches[:,:,:,:,r,s]
    return loss, pred


if __name__ == '__main__':
    print('NumPy synthetic training check only | 10 fixed digits | no test set')
    for name, spec in MODELS.items():
        weights = {}
        rng = np.random.default_rng(42)
        for i in range(101):
            loss, pred = step(digits(), spec, weights, rng)
            if i == 0:
                first = loss
            if i in (0,50,100):
                print(f'{name} step {i}: loss {loss:.5f} | predictions {pred}')
        count = sum(w.size+b.size for w,b in weights.values())
        print('Parameters:',count)
        assert np.isfinite(loss) and loss < first and pred[8] == 8
