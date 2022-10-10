import numpy as np
from scipy.optimize import linprog, milp, Bounds, LinearConstraint
import time
from datetime import datetime, timedelta
import pandas as pd


def get_A(hours):
  A = []

  for i in range(4, 9):
    if (hours - i + 1 < 0):
      continue
    for j in range(hours - i + 1):
      sm = [0 for k in range(hours)]
      for l in range(i):
        sm[j + l] = 1
      A.append(sm)
  return A

def lin_prog_smen (hours, h):
  res = []
  A = get_A(hours)
  #print("h:", h.values)
  #print("A:", A)
  A_1 = np.array(A).T.tolist()
  # print(len(h), len(A_1), len(A_1[0]))
  #h = [1, 5, 3, 1, 2, 1, 3, 5, 6, 3, 1]

  start = time.time()
  c = [1 for i in range(len(A_1[0]))]
  A_ub = A_1
  b_ub = h.values

  constraints = LinearConstraint(A_ub, b_ub)
  m = milp(c, constraints=constraints, integrality=1, bounds=[0, np.inf])
  #print(m.x, len(m.x), len(A_1))
  stop = time.time()
  #print("Время :")
  #print(stop - start)

  #print(m)
  if m.status == 0:
    res_smen = m.x
    for i in range(len(res_smen)):
      if (res_smen[i] > 0):
        for j in range(int(res_smen[i])):
          res.append(A[i])
        # print(A[i])
  return res


def to_time(str):
  return datetime.strptime(str, '%Y-%m-%d %H:%M:%S')

res_partn_cnt = pd.read_csv('res_partn_cnt.csv')

#res_partn_cnt = pd.concat([res_partn_cnt[5:29], res_partn_cnt[30:]])

res_partn_cnt['datetime'] = res_partn_cnt.apply(lambda x: to_time(x['date']), axis=1)

res_partn_cnt = res_partn_cnt.drop(columns = 'date')

res_partn_cnt["date"] = res_partn_cnt["datetime"].dt.date
res_partn_cnt["time"] = res_partn_cnt["datetime"].dt.time

res_partn_cnt = res_partn_cnt.drop(columns = 'datetime')


#print(res_partn_cnt)
res_partn_cnt['delivery_area_id'].astype('int')


res_array = []
res_origin_array = []

max_area_id = np.max(res_partn_cnt['delivery_area_id'])
#print(max_area_id)
# идем по всем областям доставки
for i in range(int(max_area_id)+1):
  arr = res_partn_cnt[res_partn_cnt['delivery_area_id'] == i]
  # если область пропущена, то добавляем пустое начение в массив областей и идем дальеш
  if (arr.empty):
    res_array.append({})
    res_origin_array.append({})
    continue
  # ищем начало и конец в данных по дате в области
  from_date = np.min(arr['date'])
  to_date = np.max(arr['date'])

  delta = to_date - from_date + timedelta(days=1)
  date_arr = []
  res_list = []
  origin_list = []
# идем по всем дням

  for cnt_days in range(delta.days):
    # выбираем таблицу по конкретному дню в конкретной области
    tek_date = from_date + timedelta(days=cnt_days)
    tec_day_and_area_table = arr[arr['date'] == tek_date]

    from_time = np.min(tec_day_and_area_table['time'])
    to_time = np.max(tec_day_and_area_table['time'])

    delta_time = to_time.hour - from_time.hour + 1
    hours = int(delta_time)
    #print("DAYS:", cnt_days, i)

    cnt_part = tec_day_and_area_table['partners_min_cnt']

    res_matr = lin_prog_smen(hours, cnt_part)
    # print(res_matr)
    date_arr.append(tek_date.strftime("%Y-%m-%d"))
    res_list.append([from_time.hour, res_matr])
    origin_list.append(cnt_part.values)

    a = {k:v for k, v in zip(date_arr, res_list)}
    b = {k: v for k, v in zip(date_arr, origin_list)}
  res_array.append(a)
  res_origin_array.append((b))

#print(res_array[0]['2021-09-22'])
# print(res_array[0]['2021-09-23'])

print("\n\n\n", res_array)

#f = open('text.txt', 'r')

#with open("text.txt", "w") as file:
 # print(res_array, file=file)

#with open("text_orig.txt", "w") as file:
 # print(res_origin_array, file=file)

