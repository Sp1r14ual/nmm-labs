import random
import numpy as np
import matplotlib.pyplot as plt
from psi_function import psi
from P_fun import P
from matrix_alpha import matrix_alpha


class SplineSolver:
    """Класс для решения задачи сплайн-аппроксимации с регуляризацией"""
    
    def __init__(self, x_0, x_last, h_data, h_unit):
        # Инициализация параметров сетки и данных
        self.x_0 = x_0        # Начало интервала
        self.x_last = x_last  # Конец интервала
        self.h_data = h_data  # Шаг для входных данных
        self.h_unit = h_unit  # Шаг для узлов сплайна
        self._setup_data()    # Вызов метода настройки данных
    
    def _setup_data(self):
        """Инициализация данных и сетки"""
        # Создание массива точек для входных данных с заданным шагом
        self.x_in = np.arange(self.x_0, self.x_last + 0.1 * self.h_data, self.h_data)
        # Создание массива узлов сплайна
        self.x_unit = np.arange(self.x_0, self.x_last + 0.1 * self.h_unit, self.h_unit)
        # Инициализация весовых коэффициентов (все = 1 в начале)
        self.omega = np.ones(len(self.x_in))
        
        # Вывод информации о созданных сетках
        print(f"Узлы данных: {self.x_in}")
        print(f"Шаг между узлами: {self.h_unit}")
        print(f"Количество узлов: {len(self.x_unit)}")
        print(f"Количество локальных участков: {len(self.x_unit) - 1}")
    
    def f(self, x):
        """Целевая функция для аппроксимации"""
        # y = 0.1 * x**3 - 0.8 * x
        # y = np.sin(x)
        y = np.sin(x**2) * np.cos(x)
        y += random.random() * 10

        return y

 
    def compute_local_matrices(self, x_in, x_unit, omega):
        """Вычисление локальных матриц A для каждого сегмента"""
        n_segments = len(x_unit) - 1  # Количество сегментов между узлами
        A_loc = np.zeros((n_segments, 4, 4))  # 4x4 матрица для каждого сегмента
        
        # Проход по всем сегментам сетки
        for n in range(n_segments):
            x_start, x_end = x_unit[n], x_unit[n + 1]  # Границы текущего сегмента
            
            # Маска для точек, попадающих в текущий сегмент
            segment_mask = (x_in >= x_start) & (x_in <= x_end)
            x_segment = x_in[segment_mask]      # Точки в сегменте
            omega_segment = omega[segment_mask] # Веса точек в сегменте
            
            # Пропуск пустых сегментов
            if len(x_segment) == 0:
                continue
                
            # Заполнение матрицы для текущего сегмента
            for i in range(4):  # По всем базисным функциям (4 на сегмент)
                # Вычисление i-й базисной функции во всех точках сегмента
                psi_i = psi(x_segment, (x_start, x_end), i)
                for j in range(4):
                    # Вычисление j-й базисной функции
                    psi_j = psi(x_segment, (x_start, x_end), j)
                    # Скалярное произведение с весами: Σ ω·ψ_i·ψ_j
                    A_loc[n, i, j] = np.sum(omega_segment * psi_i * psi_j)
        
        return A_loc
    
    def compute_local_vectors(self, x_in, f_in, x_unit, omega):
        """Вычисление локальных векторов b для каждого сегмента"""
        n_segments = len(x_unit) - 1
        b_loc = np.zeros((n_segments, 4))  # Вектор из 4 элементов для каждого сегмента
        
        for n in range(n_segments):
            x_start, x_end = x_unit[n], x_unit[n + 1]
            
            # Выбор точек и значений функции в текущем сегменте
            segment_mask = (x_in >= x_start) & (x_in <= x_end)
            x_segment = x_in[segment_mask]
            f_segment = f_in[segment_mask]
            omega_segment = omega[segment_mask]
            
            if len(x_segment) == 0:
                continue
                
            for i in range(4):
                # Вычисление i-й базисной функции
                psi_i = psi(x_segment, (x_start, x_end), i)
                # Скалярное произведение: Σ ω·ψ_i·f
                b_loc[n, i] = np.sum(omega_segment * psi_i * f_segment)
        
        return b_loc
    
    def assemble_global_system(self, A_loc, b_loc, n_nodes):
        """Сборка глобальной системы из локальных матриц и векторов"""
        # Инициализация глобальной матрицы (2 степени свободы на узел)
        A_global = np.zeros((2 * n_nodes, 2 * n_nodes))
        # Инициализация глобального вектора правой части
        b_global = np.zeros(2 * n_nodes)
        
        # Сборка системы методом конечных элементов
        for n in range(len(A_loc)):
            k = 2 * n  # Начальный индекс для текущего сегмента в глобальной системе
            
            # Добавление локальной матрицы в глобальную
            A_global[k:k+4, k:k+4] += A_loc[n]
            # Добавление локального вектора в глобальный
            b_global[k:k+4] += b_loc[n]
        
        return A_global, b_global
    
    def solve_system(self, x_in, f_in, x_unit, omega, alpha=0):
        """Решение СЛАУ для сплайн-аппроксимации"""
        # Формирование локальных матриц жесткости
        A_loc = self.compute_local_matrices(x_in, x_unit, omega)
        # Формирование локальных векторов нагрузки
        b_loc = self.compute_local_vectors(x_in, f_in, x_unit, omega)
        
        # Добавление регуляризации для устойчивости решения
        if alpha > 0:
            for n in range(len(A_loc)):
                h = x_unit[n + 1] - x_unit[n]  # Длина сегмента
                # Добавление матрицы регуляризации, умноженной на коэффициент alpha
                A_loc[n] += alpha * matrix_alpha(h)
        
        # Сборка глобальной системы уравнений
        A_global, b_global = self.assemble_global_system(A_loc, b_loc, len(x_unit))
        # Решение системы линейных уравнений
        q = np.linalg.solve(A_global, b_global)
        
        return q  # Вектор коэффициентов сплайна
    
    def filter_outliers(self, max_iterations=10, deviation_factor=2):
        """Итерационная фильтрация выбросов методом уменьшения весов"""
        # Вычисление значений функции в узлах данных
        f_in = np.array([self.f(x) for x in self.x_in])
        # Создание плотной сетки для построения графиков
        n_p = 1000
        x_dense = np.linspace(self.x_0, self.x_last, n_p)
        
        # Создание фигуры для визуализации процесса фильтрации
        fig, ax = plt.subplots(figsize=(9, 5))
        
        # Итерационный процесс фильтрации
        for iteration in range(max_iterations):
            # Решение системы с текущими весами
            q = self.solve_system(self.x_in, f_in, self.x_unit, self.omega)
            # Вычисление значений сплайна в точках данных
            f_spline = P(self.x_in, self.x_unit, q)
            
            # Вычисление отклонений сплайна от исходных данных
            deviations = np.abs(f_spline - f_in)
            # Среднее отклонение для нормализации
            avg_deviation = np.mean(deviations)
            
            print(f"Итерация {iteration + 1}: Среднее отклонение: {avg_deviation:.6f}")
            
            # Поиск выбросов: точки с отклонением > factor * среднее отклонение
            outlier_mask = (deviations >= deviation_factor * avg_deviation) & (self.omega == 1)
            n_outliers = np.sum(outlier_mask)  # Количество найденных выбросов
            
            # Критерий остановки: нет новых выбросов
            if n_outliers == 0:
                break
                
            # Уменьшение весов для выбросов
            self.omega[outlier_mask] /= deviation_factor
            print(f"Обнаружено выбросов: {n_outliers}")
            
            # Визуализация текущего состояния сплайна
            P_values = P(x_dense, self.x_unit, q)
            ax.plot(x_dense, P_values, label=f'Фильтрация №{iteration + 1}')
        
        return fig, ax, f_in
    
    def run_analysis(self, alphas=None):
        """Запуск полного анализа с различными параметрами регуляризации"""
        # Параметры регуляризации по умолчанию
        if alphas is None:
            alphas = [0, 3, 6, 10]
        
        # Вычисление исходных данных
        f_in = np.array([self.f(x) for x in self.x_in])
        # Создание плотной сетки для гладких графиков
        n_p = 1000
        x_dense = np.linspace(self.x_0, self.x_last, n_p)
        
        # Этап 1: Фильтрация выбросов
        fig, ax, f_in = self.filter_outliers()
        
        # Этап 2: Анализ влияния параметра регуляризации
        for alpha in alphas:
            # Решение с текущим параметром регуляризации
            q = self.solve_system(self.x_in, f_in, self.x_unit, self.omega, alpha)
            P_values = P(x_dense, self.x_unit, q)
            # Построение сплайна для данного alpha
            ax.plot(x_dense, P_values, label=f'alpha = {alpha}')
        
        # Финальный сплайн без регуляризации после фильтрации
        q_final = self.solve_system(self.x_in, f_in, self.x_unit, self.omega)
        P_values_final = P(x_dense, self.x_unit, q_final)
        # Выделение финального сплайна более толстой линией
        ax.plot(x_dense, P_values_final, label='P (финальный)', linewidth=2)
        
        # Отображение исходных данных
        ax.scatter(self.x_in, f_in, label="Исходные данные", color='red', alpha=0.6)
        
        # Настройка внешнего вида графика
        ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0)
        ax.set_xlabel("x")
        ax.set_ylabel("Value")
        ax.grid(True)
        fig.tight_layout()  # Автоматическая подгонка размеров
        
        return fig


def main():
    """Основная функция - точка входа в программу"""
    # Параметры задачи:
    x_0, x_last = -4, 4    # Интервал аппроксимации
    h_data, h_unit = 0.4, 1.0  # Шаги для данных и узлов сплайна
    
    # Создание экземпляра решателя
    solver = SplineSolver(x_0, x_last, h_data, h_unit)
    # Запуск полного анализа и получение графика
    fig = solver.run_analysis()
    # Отображение графика
    plt.show()


# Стандартная конструкция для запуска из командной строки
if __name__ == "__main__":
    main()