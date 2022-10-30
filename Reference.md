# BP 参考文档
- BP最优参数

马力 | 学习率| 训练次数\
 中马力>=50   |    0.005   |   1300\
 中马力<50   |    0.025   |   1000\
 大马力>=50   |    0.005    |   1000\
 大马力<50   |    0.015    |   1000


# RNN 参考文档
[Tensorflow实例：利用LSTM预测股票每日最高价（一）](https://blog.csdn.net/mylove0414/article/details/55805974)
[Tensorflow实例：利用LSTM预测股票每日最高价（二）](https://blog.csdn.net/mylove0414/article/details/56969181)

# 随机森林参考文档
- 关于python sklearn介绍以及简单的实例
[关于python sklearn的介绍](https://blog.csdn.net/zandaoguang/article/details/103047249)
[sklearn实现随机森林回归预测](https://blog.csdn.net/weixin_44512240/article/details/106121420)

- 关于随机森林的简介
[随机森林算法](https://blog.csdn.net/yangyin007/article/details/82385967)

### 训练代码代码实现
```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import ensemble
from sklearn.utils import shuffle 
from sklearn.preprocessing import StandardScaler

dataset = pd.read_excel('随机森林-大马力-大于50.xlsx',sheet_name = '大马力', usecols=[1,2,3,4,5,6,7,8,9,10,11],header = 0, encoding='utf-8')
dataset = shuffle(dataset)

dataset1 = pd.read_excel('随机森林-大马力-大于50.xlsx',sheet_name = '预测用', usecols=[0,1,2,3,4,5,6,7,8,9,10,11],header = 0, encoding='utf-8')
# dataset1 = dataset1[dataset1['当年销量'] >= 50]
dataset1 = dataset1[dataset1['省份'] == '陕西']
dataset1.drop(['省份'], axis=1,inplace=True)

train_dataset = dataset.values
test_dataset = dataset1.values

trainx_data = train_dataset[:,:-1]
trainy_data = train_dataset[:,-1]


testx_data = test_dataset[:,:-1]
testy_data = test_dataset[:,-1]


#数据标准化
scaler = StandardScaler() # 标准化转换
scaler.fit(testx_data)  # 训练标准化对象
x_test_Standard= scaler.transform(testx_data)   # 转换数据集
scaler.fit(trainx_data)  # 训练标准化对象
x_train_Standard= scaler.transform(trainx_data)   # 转换数据集


random_forest_regressor = ensemble.RandomForestRegressor(n_estimators=100)  # 随机森林回归,并使用20个决策树
random_forest_regressor.fit(trainx_data,trainy_data)  # 拟合模型
score = random_forest_regressor.score(testx_data, testy_data)
result = random_forest_regressor.predict(testx_data)
plt.figure()
plt.plot(np.arange(len(result)), testy_data, "go-", label="True value")
plt.plot(np.arange(len(result)), result, "ro-", label="Predict value")
plt.title(f"RandomForest---score:{score}")
plt.legend(loc="best")
plt.show()

plt.figure()
plt.plot(np.arange(len(result)), testy_data,'go-',label='true value')
plt.plot(np.arange(len(result)),result,'ro-',label='predict value')

plt.legend()
plt.show()
print("真实值，  预测值")
for i, j in zip(testy_data,result):
    print("%s    %s   %s"%(i,j, round(((j-i)/i),2)))

```
### 随机森林参数调节

```python
Ntree= np.linspace(1,301,61,endpoint=True)
Max_feather = ['sqrt',]
Max_depth = np.linspace(3,15,5, endpoint=True)
from collections import defaultdict
con = defaultdict(list)
log = open('大马力_random_forest.txt', 'a+')
for i in Max_feather:
    plt.figure(facecolor='w')
    plt.figure(figsize=[20,8])
    for j in Max_depth:
        log.write("\n\n\nstarting running Max_feather = %s,Max_depth = %s\n"%(i,j))
        err = {}
        pre = {}
        for k in Ntree:
            tf = ensemble.RandomForestRegressor(n_estimators=int(k), criterion='mse', max_depth=j, max_features=i,
                                          random_state=20)
            tf.fit(trainx_data,trainy_data)
            result = tf.predict(testx_data)
            result= np.around(result, decimals=2)
#             print(result)
            pre['%s'%(k)] = result
            err['%s'%(k)] = (abs(result-testy_data)/testy_data).mean()
            con["%s-%s"%(i,j)].append((abs(result-testy_data)/testy_data).mean())
        (u,v) = min(err.items(),key=lambda x:x[1])
        pp = min(con["%s-%s"%(i,j)])
        log.write("Ntree = %s: 最小平均误差= %s\n"%(u,pp))
        log.write("预测值为 %s\n"%pre[u])
        log.write("真实值为 %s\n"%testy_data)
        log.flush()
            
            
        plt.plot(Ntree, con["%s-%s"%(i,j)],label=u'Max_depth = %s' %j)

    plt.xlabel(u'Ntree number', fontsize=16)
    plt.ylabel(u'ABS error rate', fontsize=16)
    plt.legend(loc='upper right', fancybox=True, framealpha=0.8, fontsize=12)
    plt.grid(True)
    plt.xlim(0, 301)
    plt.ylim(0, 4.1)
    my_x_ticks = np.arange(0, 301, 10)
    my_y_ticks = np.arange(0, 4.1, 0.5)
    plt.xticks(my_x_ticks)
    plt.yticks(my_y_ticks)
    plt.title(u'随机森林中树数目、深度和错误率的关系图 Max_feather = %s'%i, fontsize=18)
    plt.show()           
```
![图片](/api/project/9654332/files/25880443/imagePreview)


