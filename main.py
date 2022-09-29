import numpy as np
import pandas as pd

#1 часть
#Загружаем данные
orders = pd.read_csv('orders.csv')

partners = pd.read_csv('partners_delays.csv')

# Объединяем в одну таблицу (тут первые 20, но если взять всю таблицу, то у меня комп умирает и очень долго)
partners_orders = pd.merge(partners [0:20], orders[0:20],
                           left_on=['dttm', 'delivery_area_id'], right_on=['date', 'delivery_area_id'], how='inner')

partners_orders = partners_orders.drop(columns=['dttm'])

#Добавляем столбец с отношением (кол-во заказов/кол-во курьеров)
def dev(x, y):
    return x/y


partners_orders['perc'] = partners_orders.apply(lambda x: dev(x['orders_cnt'], x['partners_cnt']), axis=1)

# Выделяем y - delay_rate (тартег), и выборку X_test
y_test = partners_orders['delay_rate']

X_test = partners_orders.drop(columns='delay_rate')

#Получили таблицу со столбцами:  delivery_area_id, partners_cnt, date  orders_cnt, perc
#Нужно добавить еще какие-нибудь признаки!!!!!!!!

print(X_test)
print(y_test)

# 2 часть
# Тут скачиваем предсказанные в 1-ой задаче данные (для примера пока та же табоица)
orders_new = pd.read_csv('orders.csv') #То, что мы предскажем

orders_new = orders[20:40]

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

print(orders_new)
