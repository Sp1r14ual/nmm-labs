import numpy as np
from psi_function import psi

def P(x_in, x_unit, q):
    """Вычисление значений сплайна в точках x_in"""
    # Инициализация массива для значений сплайна
    P_array = np.zeros(len(x_in))
    
    # Проход по всем точкам, в которых нужно вычислить сплайн
    for i, x in enumerate(x_in):
        # Поиск сегмента, которому принадлежит текущая точка x
        for j in range(len(x_unit) - 1):
            if x_unit[j] <= x <= x_unit[j + 1]:
                # Вычисление значения сплайна как линейной комбинации базисных функций
                for k in range(4):  # 4 базисные функции на сегмент
                    # q[2*j + k] - коэффициент при k-й базисной функции в j-м сегменте
                    P_array[i] += q[2 * j + k] * psi(x, (x_unit[j], x_unit[j + 1]), k)
                break  # Прерывание после нахождения нужного сегмента
    
    return P_array