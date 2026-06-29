import numpy as np
def l2_normalize_np(x, axis=-1, eps=1e-12):
    x=np.asarray(x,dtype='float32'); n=np.linalg.norm(x,axis=axis,keepdims=True); return x/np.maximum(n,eps)
def normalize_image_np(image, mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5)):
    arr=image.astype('float32')/255.0; return ((arr-mean)/std).transpose(2,0,1)
def split_batches(items, batch_size:int):
    if batch_size <= 0: raise ValueError('batch_size must be positive')
    for i in range(0,len(items),batch_size): yield items[i:i+batch_size]
