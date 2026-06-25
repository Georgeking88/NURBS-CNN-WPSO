import os
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import ALLNET
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.autograd import Variable
import h5py
import pandas as pd
import scipy.io
from scipy.io import savemat
import time
from sklearn.metrics import mean_absolute_error, mean_squared_error

start_time = time.time()
data = scipy.io.loadmat('NURBS_RCS2X_WRJ_XYZ_20.mat')
x=data['NURBS_SURF_XYZ']
ALL = x[:, :, :, :]
All = pd.read_csv('NURBS_RCS2_WRJ.csv',header=None)
All = All.values

numb=1
x = np.array(ALL[0:18000,:,:,:])
y = np.array(All[0:18000,0:1])
x = torch.from_numpy(x).float()
y = torch.from_numpy(y).float()
x1 = np.array(ALL[18000:,:,:,:])
y1 = np.array(All[18000:,0:1])
x1 = torch.from_numpy(x1).float()
y1 = torch.from_numpy(y1).float()
train_set = zip(x, y)
test_set = zip(x1, y1)
batch_size=32

train_loader = DataLoader(list(train_set), batch_size=batch_size, shuffle=True)  # 训练数据
test_loader  = DataLoader(list(test_set), batch_size=batch_size, shuffle=False)  # 测试数据

x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
y = torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
x1 = torch.nan_to_num(x1, nan=0.0, posinf=0.0, neginf=0.0)
y1 = torch.nan_to_num(y1, nan=0.0, posinf=0.0, neginf=0.0)

model = ALLNET.YCNN()
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, betas=(0.9, 0.999), eps=1e-08, weight_decay=0, amsgrad=False)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.6)

train_losses = []
train_acces = []
eval_losses = []
eval_acces = []

for e in range(150):
    epoch_start = time.time()
    train_loss = 0
    train_acc = 0
    model.train()
    for im, label in train_loader:
        out = model(im)
        loss = criterion(out[0], label)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
    scheduler.step()
    aqy = len(train_loader)
    train_losses.append(train_loss / len(train_loader))
    eval_loss = 0
    eval_acc = 0
    model.eval()
    for im, label in test_loader:
        im = Variable(im)
        label = Variable(label)
        out = model(im)
        loss = criterion(out[0], label)
        eval_loss += loss.item()
    if e > 0:
        if (eval_loss / len(test_loader)) < min(eval_losses):
            torch.save(model.state_dict(), "NURBS_CNN20_RCS_WRJ_ALL2.pth")
    eval_losses.append(eval_loss / len(test_loader))
    epoch_end = time.time()
    print(
        f'epoch: {e}, Train Loss: {train_loss / len(train_loader):.6f}, Eval Loss: {eval_loss / len(test_loader):.6f}, 耗时: {epoch_end - epoch_start:.2f}秒')
end_time = time.time()
total_time = end_time - start_time
file_name = 'NURBS_SURF_LOSS_CNN20_WRJ_ALL2.mat'
savemat(file_name, {'train_loss':train_losses,'eval_loss':eval_losses})
plt.plot(train_losses[1:])
plt.plot(eval_losses[1:])
plt.title('Error Function')
plt.show()

model.load_state_dict(torch.load("NURBS_CNN20_RCS_WRJ_ALL2.pth", weights_only=True))
model.eval()
train_test_start_time = time.time()
out = model(x1[0:100,:,:,:])
out = out[0].detach().numpy()
test_mae = mean_absolute_error(y1[0:100].numpy(), out)
test_mse = mean_squared_error(y1[0:100].numpy(), out)
test_abs_errors = np.abs(y1[0:100].numpy().flatten() - out.flatten())
max_mae_test = np.max(test_abs_errors)
train_test_end_time = time.time()
train_test_duration = train_test_end_time - train_test_start_time
plt.plot(out[:,0])
plt.plot(y1[0:100,0])
plt.show()
UND,UP=-40,0
xx = np.linspace(UND,UP,50)
plt.scatter(y1[0:100],out)
plt.plot(xx,xx)
plt.plot(xx,xx+3,color='green')
plt.plot(xx+3,xx,color='green')
plt.xlim((UND,UP))
plt.ylim((UND,UP))
plt.xlabel("real")
plt.ylabel("predict")
plt.show()

out_train = model(x[0:100,:])
out_train = out_train[0].detach().numpy()

train_mae = mean_absolute_error(y[0:100].numpy(), out_train)
train_mse = mean_squared_error(y[0:100].numpy(), out_train)
train_abs_errors = np.abs(y[0:100].numpy().flatten() - out_train.flatten())
max_mae_train = np.max(train_abs_errors)

model.eval()
with torch.no_grad():
    train_out = model(x)
    train_out_np = train_out[0].detach().numpy()
    train_mae_full = mean_absolute_error(y.numpy(), train_out_np)
    train_mse_full = mean_squared_error(y.numpy(), train_out_np)
    test_out = model(x1)
    test_out_np = test_out[0].detach().numpy()
    test_mae_full = mean_absolute_error(y1.numpy(), test_out_np)
    test_mse_full = mean_squared_error(y1.numpy(), test_out_np)

plt.plot(out[:,0])
plt.plot(y[0:100,0])
plt.show()
plt.scatter(y[0:100],out)
plt.plot(xx,xx)
plt.plot(xx,xx+3,color='green')
plt.plot(xx+3,xx,color='green')
plt.xlim((UND,UP))
plt.ylim((UND,UP))
plt.xlabel("real")
plt.ylabel("predict")
plt.show()

model.eval()
outall=[]
ALL = torch.from_numpy(ALL).float()

num_batches = (ALL.shape[0] + 99) // 100
for i in range(num_batches):
    start_idx = i * 100
    end_idx = min((i + 1) * 100, ALL.shape[0])
    if start_idx < ALL.shape[0]:
        batch = ALL[start_idx:end_idx, :, :, :]
        if batch.shape[0] > 0:
            out = model(batch)
            out = out[0].detach().numpy()
            outall.append(out[:, 0])

combined = np.concatenate(outall, axis=0)
np.savetxt('NURBS_CNN20_RCS_WRJ_RESULTALL2.csv', combined, delimiter=',')
os.system('NURBS_CNN20_RCS_WRJ_RESULTALL2.csv')

