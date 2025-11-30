import numpy as np

def psi(x, x_unit, l):
    """Базисные функции сплайна (векторизованная версия)"""
    # Выбор соответствующей реализации в зависимости от типа x
    if isinstance(x, (int, float)):
        return _psi_scalar(x, x_unit, l)  # Для скалярного аргумента
    else:
        return _psi_vectorized(x, x_unit, l)  # Для векторного аргумента

def _psi_scalar(x, x_unit, l):
    """Базисная функция для скалярного x (Эрмитовы кубические функции)"""
    # Проверка принадлежности точки сегменту
    if not (x_unit[0] <= x <= x_unit[1]):
        return 0.0  # Вне сегмента функция равна 0
    
    h = x_unit[1] - x_unit[0]  # Длина сегмента
    ksi = (x - x_unit[0]) / h  # Безразмерная координата [0, 1]
    
    # Выбор соответствующей базисной функции по индексу l
    if l == 0:
        # Функция формы для значения в начале сегмента
        return 1 - 3 * ksi**2 + 2 * ksi**3
    elif l == 1:
        # Функция формы для производной в начале сегмента
        return h * (ksi - 2 * ksi**2 + ksi**3)
    elif l == 2:
        # Функция формы для значения в конце сегмента
        return 3 * ksi**2 - 2 * ksi**3
    elif l == 3:
        # Функция формы для производной в конце сегмента
        return h * (-ksi**2 + ksi**3)
    else:
        raise ValueError("Недопустимый индекс базисной функции")

def _psi_vectorized(x, x_unit, l):
    """Базисная функция для векторного x (оптимизация для массивов)"""
    h = x_unit[1] - x_unit[0]
    ksi = (x - x_unit[0]) / h  # Векторизованное вычисление
    
    # Создание маски для точек внутри сегмента
    mask = (x >= x_unit[0]) & (x <= x_unit[1])
    result = np.zeros_like(x)  # Инициализация нулями
    
    # Векторизованное вычисление базисных функций только для точек внутри сегмента
    if l == 0:
        result[mask] = 1 - 3 * ksi[mask]**2 + 2 * ksi[mask]**3
    elif l == 1:
        result[mask] = h * (ksi[mask] - 2 * ksi[mask]**2 + ksi[mask]**3)
    elif l == 2:
        result[mask] = 3 * ksi[mask]**2 - 2 * ksi[mask]**3
    elif l == 3:
        result[mask] = h * (-ksi[mask]**2 + ksi[mask]**3)
    else:
        raise ValueError("Недопустимый индекс базисной функции")
    
    return result