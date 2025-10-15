import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

db = pd.read_csv('DATA006.TXT', delim_whitespace=True, header=None)

mask = (db.iloc[:, 0] == 'S') & (db.iloc[:, 22] == 'E')
db = db[mask]
db = db.iloc[:, 1:21]

db.columns = [
    'time', 'time_gps', 'lat', 'lon', 'alt', 'sat_act', 'sat_vis',
    'press', 'height', 'tempboard', 'tempout', 'o3_ppb', 'uv',
    'qx', 'qy', 'qz', 'qw', 'ax', 'ay', 'az'
]
db.drop(columns=['lat', 'lon', 'alt', 'sat_act'], inplace=True)
db = db[db['time_gps'] >= '11'].reset_index(drop=True)
db = db[db['time_gps'] <= '13:36:09']

numeric_columns = ['time', 'sat_vis', 'press', 'height', 'tempboard', 'tempout', 'o3_ppb', 'uv', 'qx', 'qy', 'qz', 'qw', 'ax', 'ay', 'az']
for col in numeric_columns:
    db[col] = pd.to_numeric(db[col], errors='coerce')
db['time_gps'] = pd.to_datetime(db['time_gps'], format='%H:%M:%S', errors='coerce')

columns_to_show = ['time', 'time_gps', 'az', 'height', 'tempboard']
print(db[columns_to_show].tail(5))

plt.figure(figsize=(15, 10))
plt.subplot(2, 1, 1)
plt.plot(db['time_gps'], db['az'], label='az')
plt.title('Линейные ускорения по высоте')
plt.xlabel('Время (ч:м:с)')
plt.ylabel('Ускорение (м/с²)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("Graph_1.pdf", bbox_inches='tight')

plt.figure()
plt.subplot(2, 1, 1)
plt.plot(db['time_gps'], db['tempboard'], label='Температура платы', color='red')
plt.plot(db['time_gps'], db['tempout'], label='Внешняя температура', color='blue')
plt.title('Температуры')
plt.xlabel('Время (мс)')
plt.ylabel('Температура (°C)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("Graph_2.pdf", bbox_inches='tight')

plt.figure() 
plt.plot(db['time_gps'], db['height'], label='Высота', color='blue', linewidth=1)
plt.title('Высота по барометру')
plt.xlabel('Время (ч:м:с)')
plt.ylabel('Высота (м)')
plt.legend()
plt.grid(True)   
plt.tight_layout()
plt.savefig("Graph_3.pdf", bbox_inches='tight')

plt.figure()
plt.subplot(1, 1, 1)
plt.scatter(db['height'], db['tempboard'], alpha=0.6, c=db.index, cmap='viridis')
plt.colorbar(label='Время')
plt.xlabel('Высота (м)')
plt.ylabel('Температура платы (°C)')
plt.title('Температура vs Высота')
plt.grid(True, alpha=0.3)   
plt.tight_layout()
plt.savefig("Graph_4.pdf", bbox_inches='tight')

plt.figure()
plt.subplot(2, 1, 1)
plt.plot(db['time_gps'], db['uv'], color='purple', alpha=0.7, linewidth=1, label='Сырые данные')
plt.title('УФ излучение - Плохие данные')
plt.xlabel('Время')
plt.ylabel('УФ индекс')
plt.grid(True, alpha=0.3)
plt.legend()   
plt.tight_layout()
plt.savefig("Graph_5.pdf", bbox_inches='tight')

plt.subplot(2, 1, 2)
max_possible_value = db['uv'].max()  
clipping_threshold = max_possible_value * 0.98  
clipped_mask = db['uv'] >= clipping_threshold
uv_filtered = db['uv'].copy()
window_size = 5  
uv_median = uv_filtered.rolling(window=window_size, center=True).median()
outlier_threshold = 3 * uv_filtered.std() 
mean_uv = uv_filtered.mean()
is_outlier = np.abs(uv_filtered - mean_uv) > outlier_threshold
uv_filtered[is_outlier] = uv_median[is_outlier]

uv_smooth = uv_filtered.rolling(window=7, center=True, min_periods=1).mean()

plt.plot(db['time_gps'], uv_smooth, color='darkviolet', linewidth=2, label='Обработанные данные')

plt.title('УФ излучение - Обработанные данные (фильтрация шумов АЦП)')
plt.xlabel('Время')
plt.ylabel('УФ индекс')
plt.grid(True, alpha=0.3)
plt.legend()   
plt.tight_layout()
plt.savefig("Graph_6.pdf", bbox_inches='tight')

plt.tight_layout()
plt.show()

