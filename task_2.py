

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,LabelEncoder
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import mean_squared_error,r2_score
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn import svm
import catboost as cb
import shap
from sklearn.inspection import permutation_importance

def dev(x, y):
  return x/y

desired_width = 400
pd.set_option('display.width', desired_width)

#1 часть
#Загружаем данные
orders = pd.read_csv('orders.csv')

partners = pd.read_csv('partners_delays.csv')

print("orders.shape, partners.shape")

print(orders.shape)
print(partners.shape)

# Объединяем в одну таблицу (если компу слишком тяжко, закомментить часть с !! по !! и взять таблицу partners_orders.csv)
#!!
# partners_orders = pd.merge(partners, orders,
#                            left_on=['dttm', 'delivery_area_id'], right_on=['date', 'delivery_area_id'], how='inner')

# partners_orders = partners_orders.drop(columns=['dttm']

# partners_orders['perc'] = partners_orders.apply(lambda x: dev(x['orders_cnt'], x['partners_cnt']), axis=1)


# print(partners_orders)


# print(partners_orders)
#partners_orders.to_csv('partners_orders.csv') 
#files.download('partners_orders.csv') раскоментить если нужно сохранить таблицу partners_orders.csv

# Выделяем y - delay_rate (тартег), и выборку X_test
# y = partners_orders['delay_rate']

# X = partners_orders.drop(columns='delay_rate')

#Получили таблицу со столбцами:  delivery_area_id, partners_cnt, date  orders_cnt, perc
# print(X_test)
# print(y_test)


#!!

#Загружаем данные, если с !! по !! было слишком тяжко 
partners_orders = pd.read_csv('partners_orders.csv')

# 2 часть
# Тут скачиваем предсказанные в 1-ой задаче данные (для примера пока та же табоица)
orders_new = pd.read_csv('orders.csv') #То, что мы предскажем

orders_new = orders[len(orders)-10:len(orders)]

#Ищем максимальное кол-во заказов в час
maximum = orders_new['orders_cnt'].max()

# Создаем таблицу с колонкой от 1 до максим кол-ва заказов
part = pd.DataFrame([i for i in range(1,maximum + 1)], columns = ['partners_cnt'])
orders_new['key'] = 1
part['key'] = 1
print(part)

#Объединяем (прямое произведение) нашу предсказанную таблицу с таблицей курьеров (от 1 до макс которая)
orders_new = pd.merge(orders_new, part, on='key').drop("key", 1)
orders_new = orders_new.sort_values(["date"], ignore_index=True)

# Считаем отношение кол-во заказов/кол-во курьеров
orders_new['perc'] = orders_new.apply(lambda x: dev(x['orders_cnt'], x['partners_cnt']), axis=1)

print("orders_new")
print(orders_new)

y = partners_orders['delay_rate']

print("partners_orders.dtypes")

print(partners_orders.dtypes)


def day_of_week(x):
    date_tek = datetime.strptime(x, "%Y-%m-%d %H:%M:%S")
    return datetime.isoweekday(date_tek)


def times_of_day(x):
    date_tek = datetime.strptime(x, "%Y-%m-%d %H:%M:%S")
    if date_tek.hour < 13:
        return 0
    elif date_tek.hour <= 16:
        return 1
    elif date_tek.hour < 21:
        return 2
    else:
        return 3


partners_orders['weekday'] = partners_orders.apply(lambda x: day_of_week(x['date']), axis=1)

partners_orders['times_of_day'] = partners_orders.apply(lambda x: times_of_day(x['date']), axis=1)

orders_new['weekday'] = orders_new.apply(lambda x: day_of_week(x['date']), axis=1)

orders_new['times_of_day'] = orders_new.apply(lambda x: times_of_day(x['date']), axis=1)

def dev(x, y):
  if y != 0:
    return x/y
  else: return 0


partners_orders = partners_orders.drop(columns=['date', 'delay_rate', 'Unnamed: 0'])
partners_orders = partners_orders.drop(columns=['orders_cnt_1_week', 'partners_cnt_1_week','delay_rate_1_week'])
date = orders_new['date'] 
orders_new = orders_new.drop(columns=['date'])

#X = partners_orders[0:40000]
#y = y[0:40000]
print("partners_orders")

print(partners_orders)


X_test = orders_new.reindex(columns=partners_orders.columns)
X_train = partners_orders
y_train = y

#X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=1)
#print(type(y_test))

scaler = StandardScaler()
# Fit on the training data
scaler.fit(X_train)
# Transform both the training and testing data
X_train = scaler.transform(X_train)
X_test = scaler.transform(X_test)

scl_2 = StandardScaler()
scl_2 = scl_2.fit(y_train.values.reshape(len(y_train), 1))

# standardization the dataset and print the first 5 rows
#y_test = scl_2.transform(y_test.values.reshape(len(y_test), 1))
y_train = scl_2.transform(y_train.values.reshape(len(y_train), 1))

train_dataset = cb.Pool(X_train, y_train)
#test_dataset = cb.Pool(X_test, y_test)

params = {'loss_function': 'MAPE',
 #'task_type': 'GPU',
 'depth': 6,
 'l2_leaf_reg': 1,
 'iterations': 1000,
 'learning_rate': 0.01}


### Тренируем
#gbr = GradientBoostingRegressor(**params)
#gbr = svm.SVR()
#gbr = LinearRegression()

model = cb.CatBoostRegressor(**params)

grid = {'iterations': [200, 350], #50 150
        'learning_rate': [0.01, 0.03], #0.1
        'depth': [6, 8, 10], #2,4
        'l2_leaf_reg': [0.2, 1, 3]}#0.2, 1
#grid_search_result = model.grid_search(grid, train_dataset,
#                                       search_by_train_test_split = True, verbose = False, plot = True)
#print(grid_search_result)

model.fit(X_train,y_train)

#gbr.fit(X_train,y_train)

### Вычисляем точность
#train_accuracy_score=gbr.score(X_train,y_train)
#print(train_accuracy_score)

#test_accuracy_score=gbr.score(X_test,y_test)
#print(test_accuracy_score)

#y_pred = gbr.predict(X_test)

pred = model.predict(X_test)
#rmse = (np.sqrt(mean_squared_error(y_test, pred)))
#r2 = r2_score(y_test, pred)
#MAPE = mean_absolute_percentage_error(y_test, pred)

#print('Testing performance')
# print('RMSE: {:.2f}'.format(rmse))
# print('R2: {:.2f}'.format(r2))
# print('MAPE: {:.2f}'.format(MAPE))

y_res = scl_2.inverse_transform(pred.reshape(len(pred), 1))
print(len(y_res))
X_res = scaler.inverse_transform(X_test)
X_res = np.column_stack((X_res, date.to_numpy()))

#еще нужно отобрать оптимальное число курьеров y_res < 0.05, дальше 3 задача 
# for i in range (len(y_res)):
#   if (y_res[i] < 0.05):
#     print ("i:", i,"X:", X_res[i],"y", y_res[i])

