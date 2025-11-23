import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix, csr_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.integrate import quad

# ============================================================================
# ОДНОМЕРНЫЙ СГЛАЖИВАЮЩИЙ СПЛАЙН С ФИЛЬТРАЦИЕЙ
# Вариант 1: использование параметра регуляризации alpha
# ============================================================================

class Hermite1D:
    """Класс для работы с одномерными эрмитовыми базисными функциями"""
    
    def __init__(self, x_left, x_right, h):
        """
        Инициализация параметров
        x_left: левая граница элемента
        x_right: правая граница элемента
        h: длина элемента
        """
        self.x_left = x_left
        self.x_right = x_right
        self.h = h
    
    def phi(self, func_num, x):
        """Значение эрмитовой базисной функции func_num в точке x"""
        if x < self.x_left or x > self.x_right:
            return 0.0
        
        ksi = (x - self.x_left) / self.h
        
        if func_num == 1:
            return 1.0 - 3.0 * ksi**2 + 2.0 * ksi**3
        elif func_num == 2:
            return self.h * (ksi - 2.0 * ksi**2 + ksi**3)
        elif func_num == 3:
            return 3.0 * ksi**2 - 2.0 * ksi**3
        elif func_num == 4:
            return self.h * (-ksi**2 + ksi**3)
        else:
            raise ValueError("Unknown function number")
    
    def phi_der(self, func_num, x):
        """Первая производная эрмитовой базисной функции"""
        if x < self.x_left or x > self.x_right:
            return 0.0
        
        ksi = (x - self.x_left) / self.h
        
        if func_num == 1:
            return (-6.0 * ksi + 6.0 * ksi**2) / self.h
        elif func_num == 2:
            return 1.0 - 4.0 * ksi + 3.0 * ksi**2
        elif func_num == 3:
            return (6.0 * ksi - 6.0 * ksi**2) / self.h
        elif func_num == 4:
            return -2.0 * ksi + 3.0 * ksi**2
        else:
            raise ValueError("Unknown function number")
    
    def phi_der2(self, func_num, x):
        """Вторая производная эрмитовой базисной функции"""
        if x < self.x_left or x > self.x_right:
            return 0.0
        
        ksi = (x - self.x_left) / self.h
        
        if func_num == 1:
            return (-6.0 + 12.0 * ksi) / (self.h**2)
        elif func_num == 2:
            return (-4.0 + 6.0 * ksi) / self.h
        elif func_num == 3:
            return (6.0 - 12.0 * ksi) / (self.h**2)
        elif func_num == 4:
            return (-2.0 + 6.0 * ksi) / self.h
        else:
            raise ValueError("Unknown function number")


class SmoothingSpline1D:
    """Класс для построения одномерного сглаживающего сплайна"""
    
    def __init__(self, x_nodes, alpha=1e-6, beta=0):
        """
        Инициализация сплайна
        x_nodes: координаты узлов сплайна
        alpha: параметр регуляризации для первых производных
        beta: параметр регуляризации для вторых производных
        """
        self.x_nodes = np.array(x_nodes)
        self.n = len(x_nodes)
        self.num_dofs = 2 * self.n  # 2 DOF на узел (значение и производная)
        
        self.alpha = alpha
        self.beta = beta
        
        # Построение элементов
        self.elements = []
        for i in range(self.n - 1):
            h = self.x_nodes[i + 1] - self.x_nodes[i]
            self.elements.append(Hermite1D(self.x_nodes[i], self.x_nodes[i + 1], h))
        
        # Матрицы системы
        self.A = lil_matrix((self.num_dofs, self.num_dofs))
        self.b = np.zeros(self.num_dofs)
        self.weights = np.ones(self.num_dofs)  # Веса для данных
        
        # Решение
        self.q = np.zeros(self.num_dofs)
    
    def add_measurement(self, x, f, weight=1.0):
        """
        Добавление измерения в систему
        x: координата измерения
        f: значение функции
        weight: вес измерения
        """
        # Поиск элемента, в который попадает точка x
        elem_idx = -1
        for i, elem in enumerate(self.elements):
            if elem.x_left <= x <= elem.x_right:
                elem_idx = i
                break
        
        if elem_idx == -1:
            return  # Точка вне области
        
        elem = self.elements[elem_idx]
        
        # Локальные индексы базисных функций
        local_nodes = [elem_idx, elem_idx + 1]
        
        # Добавление вклада в матрицу A и вектор b
        for i, node_i in enumerate(local_nodes):
            for j in range(1, 3):  # 2 базисные функции на узел
                i_global = node_i * 2 + (j - 1)
                
                # Вклад от этого измерения
                phi_ij = elem.phi(i * 2 + j, x)
                
                for k, node_k in enumerate(local_nodes):
                    for l in range(1, 3):
                        k_global = node_k * 2 + (l - 1)
                        phi_kl = elem.phi(k * 2 + l, x)
                        
                        self.A[i_global, k_global] += weight * phi_ij * phi_kl
                
                self.b[i_global] += weight * phi_ij * f
    
    def assemble_system(self, measurements):
        """
        Сборка полной системы уравнений из измерений
        measurements: список кортежей (x, f, weight)
        """
        self.A = lil_matrix((self.num_dofs, self.num_dofs))
        self.b = np.zeros(self.num_dofs)
        
        # Первое слагаемое: вклад от измерений
        for x, f, weight in measurements:
            self.add_measurement(x, f, weight)
        
        # Второе слагаемое: регуляризация первых производных
        if self.alpha > 0:
            for elem_idx, elem in enumerate(self.elements):
                # Локальная матрица жесткости для первых производных
                h = elem.h
                local_k_alpha = np.array([
                    [6.0/h, -1.0, -6.0/h, -1.0],
                    [-1.0, 2.0*h/15.0, 1.0, -h/30.0],
                    [-6.0/h, 1.0, 6.0/h, 1.0],
                    [-1.0, -h/30.0, 1.0, 2.0*h/15.0]
                ])
                
                # Глобальные индексы
                global_idx = [elem_idx * 2, elem_idx * 2 + 1, (elem_idx + 1) * 2, (elem_idx + 1) * 2 + 1]
                
                # Добавление в матрицу
                for i in range(4):
                    for j in range(4):
                        self.A[global_idx[i], global_idx[j]] += self.alpha * local_k_alpha[i, j]
    
    def solve(self):
        """Решение системы уравнений"""
        A_csr = self.A.tocsr()
        self.q = spsolve(A_csr, self.b)
    
    def evaluate(self, x):
        """Вычисление значения сплайна в точке x"""
        result = 0.0
        
        for elem_idx, elem in enumerate(self.elements):
            if elem.x_left <= x <= elem.x_right:
                # Локальные индексы
                local_nodes = [elem_idx, elem_idx + 1]
                
                for i, node_i in enumerate(local_nodes):
                    for j in range(1, 3):
                        global_idx = node_i * 2 + (j - 1)
                        phi_val = elem.phi(i * 2 + j, x)
                        result += self.q[global_idx] * phi_val
        
        return result
    
    def evaluate_derivative(self, x):
        """Вычисление первой производной сплайна в точке x"""
        result = 0.0
        
        for elem_idx, elem in enumerate(self.elements):
            if elem.x_left <= x <= elem.x_right:
                # Локальные индексы
                local_nodes = [elem_idx, elem_idx + 1]
                
                for i, node_i in enumerate(local_nodes):
                    for j in range(1, 3):
                        global_idx = node_i * 2 + (j - 1)
                        phi_der_val = elem.phi_der(i * 2 + j, x)
                        result += self.q[global_idx] * phi_der_val
        
        return result


class FilteringProcedure:
    """Класс для автоматической фильтрации зашумленных данных"""
    
    def __init__(self, x_data, f_data, alpha=1e-6, threshold=2.0, max_iterations=20):
        """
        Инициализация процедуры фильтрации
        x_data: координаты измерений
        f_data: значения измерений
        alpha: параметр регуляризации
        threshold: кратность среднего отклонения для определения выбросов
        max_iterations: максимальное количество итераций
        """
        self.x_data = np.array(x_data)
        self.f_data = np.array(f_data)
        self.alpha = alpha
        self.threshold = threshold
        self.max_iterations = max_iterations
        
        # Начальные веса
        self.weights = np.ones_like(self.x_data)
        
        # История итераций
        self.history = []
    
    def run(self):
        """Выполнение процедуры фильтрации"""
        print("=" * 70)
        print("ПРОЦЕДУРА ФИЛЬТРАЦИИ ЗАШУМЛЕННЫХ ДАННЫХ")
        print("=" * 70)
        print(f"Начальное количество точек: {len(self.x_data)}")
        print(f"Параметр регуляризации alpha: {self.alpha}")
        print(f"Пороговое значение (кратность среднего отклонения): {self.threshold}")
        print()
        
        for iteration in range(self.max_iterations):
            print(f"Итерация {iteration + 1}:")
            
            # Построение сплайна с текущими весами
            x_nodes = np.linspace(self.x_data.min(), self.x_data.max(), 
                                 max(5, len(self.x_data) // 5))
            spline = SmoothingSpline1D(x_nodes, alpha=self.alpha)
            
            # Сборка системы с текущими весами
            measurements = [(self.x_data[i], self.f_data[i], self.weights[i]) 
                          for i in range(len(self.x_data))]
            spline.assemble_system(measurements)
            spline.solve()
            
            # Вычисление отклонений
            deviations = np.array([abs(spline.evaluate(x) - f) 
                                  for x, f in zip(self.x_data, self.f_data)])
            
            mean_deviation = np.mean(deviations)
            std_deviation = np.std(deviations)
            
            print(f"  Среднее отклонение: {mean_deviation:.6e}")
            print(f"  Стандартное отклонение: {std_deviation:.6e}")
            
            # Определение выбросов
            outlier_threshold = self.threshold * mean_deviation
            outliers = deviations > outlier_threshold
            num_outliers = np.sum(outliers)
            
            print(f"  Пороговое отклонение: {outlier_threshold:.6e}")
            print(f"  Количество выбросов: {num_outliers}")
            
            # Сохранение истории
            self.history.append({
                'iteration': iteration + 1,
                'mean_deviation': mean_deviation,
                'std_deviation': std_deviation,
                'num_outliers': num_outliers,
                'spline': spline,
                'deviations': deviations.copy()
            })
            
            # Проверка сходимости
            if num_outliers == 0:
                print(f"\n✓ Сходимость достигнута на итерации {iteration + 1}")
                print(f"  Все отклонения не превышают пороговое значение")
                break
            
            # Уменьшение весов выбросов
            self.weights[outliers] *= 0.1
            print(f"  Веса выбросов уменьшены на 10%\n")
        
        print("=" * 70)
        print(f"Завершено за {len(self.history)} итераций")
        print("=" * 70)
        
        return self.history[-1]['spline'] if self.history else None
    
    def plot_results(self):
        """Визуализация результатов"""
        if not self.history:
            print("Нет данных для визуализации")
            return
        
        final_result = self.history[-1]
        spline = final_result['spline']
        deviations = final_result['deviations']
        mean_deviation = final_result['mean_deviation']
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Результаты фильтрации с использованием сглаживающего сплайна', 
                     fontsize=14, fontweight='bold')
        
        # 1. Исходные данные и сплайн
        ax = axes[0, 0]
        x_plot = np.linspace(self.x_data.min(), self.x_data.max(), 200)
        y_plot = np.array([spline.evaluate(x) for x in x_plot])
        
        ax.scatter(self.x_data, self.f_data, s=50, alpha=0.6, label='Исходные данные', color='red')
        ax.plot(x_plot, y_plot, 'b-', linewidth=2, label='Сглаживающий сплайн')
        ax.set_xlabel('x')
        ax.set_ylabel('f(x)')
        ax.set_title('Исходные данные и построенный сплайн')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 2. Отклонения
        ax = axes[0, 1]
        colors = ['red' if d > self.threshold * mean_deviation else 'green' 
                 for d in deviations]
        ax.scatter(self.x_data, deviations, c=colors, s=50, alpha=0.6)
        ax.axhline(y=self.threshold * mean_deviation, color='r', linestyle='--', 
                  label=f'Пороговое значение ({self.threshold}σ)')
        ax.axhline(y=mean_deviation, color='g', linestyle='--', 
                  label='Среднее отклонение')
        ax.set_xlabel('x')
        ax.set_ylabel('Отклонение')
        ax.set_title('Отклонения значений сплайна от исходных данных')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 3. История отклонений по итерациям
        ax = axes[1, 0]
        iterations = [h['iteration'] for h in self.history]
        mean_devs = [h['mean_deviation'] for h in self.history]
        num_outliers = [h['num_outliers'] for h in self.history]
        
        ax2 = ax.twinx()
        line1 = ax.plot(iterations, mean_devs, 'bo-', linewidth=2, markersize=8, 
                       label='Среднее отклонение')
        line2 = ax2.plot(iterations, num_outliers, 'rs-', linewidth=2, markersize=8, 
                        label='Количество выбросов')
        
        ax.set_xlabel('Номер итерации')
        ax.set_ylabel('Среднее отклонение', color='b')
        ax2.set_ylabel('Количество выбросов', color='r')
        ax.tick_params(axis='y', labelcolor='b')
        ax2.tick_params(axis='y', labelcolor='r')
        ax.set_title('История итераций фильтрации')
        ax.grid(True, alpha=0.3)
        
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax.legend(lines, labels, loc='upper center')
        
        # 4. Первая производная
        ax = axes[1, 1]
        dy_plot = np.array([spline.evaluate_derivative(x) for x in x_plot])
        ax.plot(x_plot, dy_plot, 'g-', linewidth=2, label='Первая производная')
        ax.fill_between(x_plot, dy_plot, alpha=0.3, color='green')
        ax.set_xlabel('x')
        ax.set_ylabel("f'(x)")
        ax.set_title('Первая производная сплайна')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('spline_filtering_results.png', dpi=150, bbox_inches='tight')
        print("\nГрафики сохранены в файл 'spline_filtering_results.png'")
        plt.show()


# ============================================================================
# ТЕСТИРОВАНИЕ НА СИНТЕТИЧЕСКИХ ДАННЫХ
# ============================================================================

def generate_noisy_data(func, x_range, num_points=50, noise_level=0.1, num_outliers=5):
    """
    Генерация зашумленных данных с выбросами
    func: аналитическая функция
    x_range: кортеж (x_min, x_max)
    num_points: количество точек
    noise_level: уровень шума (стандартное отклонение)
    num_outliers: количество выбросов
    """
    x = np.linspace(x_range[0], x_range[1], num_points)
    f = np.array([func(xi) for xi in x])
    
    # Добавление нормального шума
    noise = np.random.normal(0, noise_level * np.max(np.abs(f)), size=len(x))
    f_noisy = f + noise
    
    # Добавление выбросов
    outlier_indices = np.random.choice(len(x), num_outliers, replace=False)
    outlier_magnitude = 3.0 * noise_level * np.max(np.abs(f))
    for idx in outlier_indices:
        f_noisy[idx] += np.random.choice([-1, 1]) * outlier_magnitude
    
    return x, f_noisy, f  # Возвращаем также чистую функцию для сравнения


if __name__ == "__main__":
    # Пример 1: Синусоидальная функция
    print("\n" + "="*70)
    print("ПРИМЕР 1: Синусоидальная функция")
    print("="*70)
    
    def test_func1(x):
        return np.sin(x)
    
    x_test1, f_test1, f_exact1 = generate_noisy_data(
        test_func1, 
        (0, 2*np.pi), 
        num_points=60,
        noise_level=0.15,
        num_outliers=8
    )
    
    filter1 = FilteringProcedure(x_test1, f_test1, alpha=1e-5, threshold=2.0)
    spline1 = filter1.run()
    
    # Пример 2: Квадратичная функция
    print("\n" + "="*70)
    print("ПРИМЕР 2: Квадратичная функция")
    print("="*70)
    
    def test_func2(x):
        return (x - 1)**2
    
    x_test2, f_test2, f_exact2 = generate_noisy_data(
        test_func2,
        (0, 2),
        num_points=50,
        noise_level=0.05,
        num_outliers=5
    )
    
    filter2 = FilteringProcedure(x_test2, f_test2, alpha=1e-4, threshold=2.5)
    spline2 = filter2.run()
    
    # Визуализация
    print("\nСоздание графиков...")
    filter1.plot_results()
    filter2.plot_results()
    
    print("\n" + "="*70)
    print("Программа завершена успешно!")
    print("="*70)
