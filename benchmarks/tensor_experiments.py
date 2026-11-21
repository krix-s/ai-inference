#tensor attributes -> shape, ndim, dtype, device
import torch
x = torch.tensor([
    [1,2,3],
    [4,5,6]
])
print(x)
print(x.shape)
print(x.ndim)#dimensions
print(x.dtype) #datatype
print(x.device)

a = torch.arange(12).reshape(3,4)
print(a)
print(a.shape, a.ndim, a.dtype, a.device)

x = torch.tensor([
    [10, 20, 30, 40],
    [50, 60, 70, 80],
    [90, 100, 110, 120]
])
print(x[:1])
print(x[0,:])
print(x[:,1])
print(x[2,:])
print(x[:,:2])

print("st")
a = torch.tensor([[1, 2], [3, 4]])
b = torch.tensor([[5, 6], [7, 8]])
print(a @ b)
print("brk")
print(torch.matmul(a,b))
