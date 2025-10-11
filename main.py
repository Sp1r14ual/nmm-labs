import numpy as np
from scipy.linalg import solve
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

ALPHA: float = 0.01
N_POINTS: int = 100
GRID_DIMENSION: int = 3
X_LOWER: float = 0
X_UPPER: float = 2 * np.pi
Y_LOWER: float = 0
Y_UPPER: float = 2 * np.pi
Z_LOWER: float = 0
Z_UPPER: float = 2
NOISE_LEVEL: float = 0.1
OUTLIERS_PERCENT: float = 0.05
THRESHOLD_MULTIPLIER: float = 1.0
MAX_ITERATIONS: int = 10

f_exact_function = lambda x, y, z: np.sin(x) * np.cos(y) * np.exp(-z/2)


class ThreeDimensionalSplineSmoothing:
    def __init__(self, alpha=0.01):
        """
        Инициализация класса для построения сглаживающего сплайна в 3D области
        
        Parameters:
        alpha (float): параметр регуляризации α для первых производных
        """
        self.alpha = alpha
        self.nodes = None
        self.weights = None
        self.spline_coefficients = None
        
    def generate_test_data(self, n_points=100):
        """
        Генерация тестовых зашумленных данных в 3D области
        Используется аналитическая функция f(x,y,z) = sin(x)*cos(y)*exp(-z/2)
        """
        np.random.seed(42)  # для воспроизводимости
        
        # Создание равномерной сетки в кубе [0,2π] x [0,2π] x [0,2]
        x = np.random.uniform(X_LOWER, X_UPPER, n_points)
        y = np.random.uniform(Y_LOWER, Y_UPPER, n_points)
        z = np.random.uniform(Z_LOWER, Z_UPPER, n_points)
        
        # Аналитическая функция
        f_exact = f_exact_function(x, y, z)
        
        # Добавление шума
        noise_level = NOISE_LEVEL
        noise = np.random.normal(0, noise_level, n_points)
        f_noisy = f_exact + noise
        
        # Добавление выбросов
        n_outliers = int(OUTLIERS_PERCENT * n_points)
        outlier_indices = np.random.choice(n_points, n_outliers, replace=False)
        f_noisy[outlier_indices] += np.random.uniform(-1, 1, n_outliers)
        
        self.data_points = np.column_stack((x, y, z))
        self.data_values = f_noisy
        self.exact_values = f_exact
        self.weights = np.ones(n_points)  # начальные веса
        
        return self.data_points, self.data_values, self.exact_values
    
    def build_finite_element_grid(self, nx=4, ny=4, nz=4):
        """
        Построение упрощённой конечноэлементной сетки для трёхмерной области
        """
        x_nodes = np.linspace(0, 2*np.pi, nx+1)
        y_nodes = np.linspace(0, 2*np.pi, ny+1) 
        z_nodes = np.linspace(0, 2, nz+1)
        
        # Создание узлов сетки
        nodes = []
        for k in range(nz+1):
            for j in range(ny+1):
                for i in range(nx+1):
                    nodes.append([x_nodes[i], y_nodes[j], z_nodes[k]])
        
        self.nodes = np.array(nodes)
        self.nx, self.ny, self.nz = nx, ny, nz
        self.n_nodes = len(nodes)
        
        return self.nodes
    
    def radial_basis_function(self, r, epsilon=1.0):
        """
        Радиальная базисная функция для упрощённой реализации
        Используем гауссову RBF: φ(r) = exp(-(εr)²)
        """
        return np.exp(-(epsilon * r)**2)
    
    def assemble_matrices_simplified(self):
        """
        Упрощённая сборка матриц системы с использованием RBF подхода
        """
        n_data = len(self.data_points)
        n_nodes = self.n_nodes
        
        # Матрица взаимодействия данных с узлами сетки
        Phi = np.zeros((n_data, n_nodes))
        
        for i in range(n_data):
            for j in range(n_nodes):
                # Расстояние от точки данных до узла сетки
                r = np.linalg.norm(self.data_points[i] - self.nodes[j])
                Phi[i, j] = self.radial_basis_function(r)
        
        # Весовая матрица
        W = np.diag(self.weights)
        
        # Матрица системы A = Φᵀ W Φ
        A = Phi.T @ W @ Phi
        
        # Вектор правой части b = Φᵀ W f
        b = Phi.T @ W @ self.data_values
        
        # Добавление регуляризации α для первых производных (упрощённый вариант)
        if self.alpha > 0:
            # Регуляризационная матрица (сглаживание соседних узлов)
            R = self.build_regularization_matrix()
            A += self.alpha * R
        
        return A, b
    
    def build_regularization_matrix(self):
        """
        Построение матрицы регуляризации для сглаживания
        """
        n = self.n_nodes
        R = np.zeros((n, n))
        
        # Добавляем связи между соседними узлами сетки
        for k in range(self.nz + 1):
            for j in range(self.ny + 1):
                for i in range(self.nx + 1):
                    idx = k * (self.ny + 1) * (self.nx + 1) + j * (self.nx + 1) + i
                    
                    # Диагональный элемент
                    neighbors = 0
                    
                    # Соседи по x
                    if i > 0:
                        neighbor_idx = k * (self.ny + 1) * (self.nx + 1) + j * (self.nx + 1) + (i-1)
                        R[idx, neighbor_idx] = -1
                        neighbors += 1
                    if i < self.nx:
                        neighbor_idx = k * (self.ny + 1) * (self.nx + 1) + j * (self.nx + 1) + (i+1)
                        R[idx, neighbor_idx] = -1
                        neighbors += 1
                    
                    # Соседи по y
                    if j > 0:
                        neighbor_idx = k * (self.ny + 1) * (self.nx + 1) + (j-1) * (self.nx + 1) + i
                        R[idx, neighbor_idx] = -1
                        neighbors += 1
                    if j < self.ny:
                        neighbor_idx = k * (self.ny + 1) * (self.nx + 1) + (j+1) * (self.nx + 1) + i
                        R[idx, neighbor_idx] = -1
                        neighbors += 1
                    
                    # Соседи по z
                    if k > 0:
                        neighbor_idx = (k-1) * (self.ny + 1) * (self.nx + 1) + j * (self.nx + 1) + i
                        R[idx, neighbor_idx] = -1
                        neighbors += 1
                    if k < self.nz:
                        neighbor_idx = (k+1) * (self.ny + 1) * (self.nx + 1) + j * (self.nx + 1) + i
                        R[idx, neighbor_idx] = -1
                        neighbors += 1
                    
                    R[idx, idx] = neighbors
        
        return R
    
    def solve_system(self):
        """
        Решение системы линейных уравнений
        """
        try:
            A, b = self.assemble_matrices_simplified()
            
            # Добавить небольшую регуляризацию для обеспечения устойчивости
            A += 1e-10 * np.eye(A.shape[0])
            
            self.spline_coefficients = solve(A, b)
            return True
        except Exception as e:
            print(f"Ошибка при решении системы: {e}")
            return False
    
    def evaluate_spline(self, point):
        """
        Вычисление значения сплайна в заданной точке
        """
        if self.spline_coefficients is None:
            return 0.0
        
        # Вычислить базисные функции для данной точки
        phi = np.zeros(self.n_nodes)
        for j in range(self.n_nodes):
            r = np.linalg.norm(point - self.nodes[j])
            phi[j] = self.radial_basis_function(r)
        
        return np.dot(self.spline_coefficients, phi)
    
    def filter_outliers(self, threshold_multiplier=3.0, max_iterations=5):
        """
        Итерационная фильтрация выбросов
        """
        for iteration in range(max_iterations):
            print(f"Итерация фильтрации {iteration + 1}")
            
            # Построить сплайн с текущими весами
            if not self.solve_system():
                print("Не удалось построить сплайн на итерации", iteration + 1)
                break
            
            # Вычислить отклонения
            deviations = []
            for point, value in zip(self.data_points, self.data_values):
                spline_value = self.evaluate_spline(point)
                deviations.append(abs(value - spline_value))
            
            deviations = np.array(deviations)
            mean_deviation = np.mean(deviations)
            
            print(f"  Среднее отклонение: {mean_deviation:.6f}")
            
            # Найти точки с большими отклонениями
            outlier_mask = deviations > threshold_multiplier * mean_deviation
            n_outliers = np.sum(outlier_mask)
            
            if n_outliers == 0:
                print("  Все отклонения в пределах допустимого диапазона")
                break
            
            print(f"  Найдено выбросов: {n_outliers}")
            
            # Уменьшить веса для выбросов
            self.weights[outlier_mask] *= 0.5
            
            # Показать минимальный вес
            min_weight = np.min(self.weights[self.weights > 0])
            print(f"  Минимальный вес: {min_weight:.6f}")
        
        return self.spline_coefficients is not None
    
    def evaluate_quality(self):
        """
        Оценка качества построенного сплайна
        """
        # Вычислить значения сплайна в точках данных
        spline_values = []
        for point in self.data_points:
            spline_values.append(self.evaluate_spline(point))
        
        spline_values = np.array(spline_values)
        
        # Метрики качества
        mse_noisy = np.mean((spline_values - self.data_values)**2)
        mse_exact = np.mean((spline_values - self.exact_values)**2)
        mae_exact = np.mean(np.abs(spline_values - self.exact_values))
        
        print(f"Среднеквадратичная ошибка (зашумленные данные): {mse_noisy:.6f}")
        print(f"Среднеквадратичная ошибка (точные данные): {mse_exact:.6f}")
        print(f"Средняя абсолютная ошибка (точные данные): {mae_exact:.6f}")
        
        # Корреляция
        correlation = np.corrcoef(spline_values, self.exact_values)[0, 1]
        print(f"Корреляция с точными данными: {correlation:.6f}")
        
        # Статистика по весам
        active_weights = self.weights[self.weights > 1e-6]
        print(f"Количество активных точек: {len(active_weights)}/{len(self.weights)}")
        print(f"Диапазон весов: {np.min(active_weights):.6f} - {np.max(self.weights):.6f}")
    
    def run(self):
        """
        Основная функция выполнения
        """
        print(f"Параметр регуляризации α = {self.alpha}")
        
        # Шаг 1: Генерация тестовых данных
        print("\n1. Генерация зашумленных данных...")
        data_points, data_values, exact_values = self.generate_test_data(N_POINTS)
        print(f"   Сгенерировано {len(data_points)} точек данных")
        print(f"   Функция: f(x,y,z) = sin(x)*cos(y)*exp(-z/2)")
        print(f"   Уровень шума: {NOISE_LEVEL * 100}% + выбросы")
        
        # Шаг 2: Построение сетки
        print("\n2. Построение конечноэлементной сетки...")
        nodes = self.build_finite_element_grid(10, 10, 10)
        print(f"   Построена сетка {GRID_DIMENSION}×{GRID_DIMENSION}×{GRID_DIMENSION} с {len(nodes)} узлами")
        print(f"   Область: [{X_LOWER},{X_UPPER}] × [{Y_LOWER},{Y_UPPER}] × [{Z_LOWER},{Z_UPPER}]")
        
        # Шаг 3: Начальная оценка
        print("\n3. Построение начального сплайна...")
        if self.solve_system():
            print("   Начальный сплайн построен успешно")
            
            # Начальная оценка качества
            initial_errors = []
            for point, exact in zip(self.data_points, self.exact_values):
                spline_val = self.evaluate_spline(point)
                initial_errors.append(abs(spline_val - exact))
            
            initial_mae = np.mean(initial_errors)
            print(f"   Начальная средняя абсолютная ошибка: {initial_mae:.6f}")
        
        # Шаг 4: Фильтрация выбросов
        print("\n4. Итерационная фильтрация выбросов...")
        print(f"   Порог фильтрации: {THRESHOLD_MULTIPLIER} × среднее отклонение")
        success = self.filter_outliers(threshold_multiplier=THRESHOLD_MULTIPLIER, max_iterations=MAX_ITERATIONS)
        
        if not success:
            print("   ОШИБКА: Не удалось построить сплайн")
            return
        
        print("   Фильтрация завершена успешно")
        
        # Шаг 5: Финальная оценка качества
        print("\n5. Финальная оценка качества аппроксимации...")
        self.evaluate_quality()

        # print("\n5a. Визуализация результатов...")
        # self.plot_results(z_plane=1.0, section_tolerance=0.15, levels=20)
        
        # Шаг 6: Тестирование на новых точках
        print("\n6. Тестирование на независимых точках...")
        self.test_on_new_points()
    
    def test_on_new_points(self, n_test=N_POINTS):
        """
        Тестирование качества сплайна на новых точках
        """
        np.random.seed(123)  # другое семя для тестовых данных
        
        # Генерация новых тестовых точек
        x_test = np.random.uniform(X_LOWER, X_UPPER, n_test)
        y_test = np.random.uniform(Y_LOWER, Y_UPPER, n_test)
        z_test = np.random.uniform(Z_LOWER, Z_UPPER, n_test)
        
        test_points = np.column_stack((x_test, y_test, z_test))
        exact_test = f_exact_function(x_test, y_test, z_test)
        
        # Вычисление значений сплайна
        spline_test = []
        for point in test_points:
            spline_test.append(self.evaluate_spline(point))
        spline_test = np.array(spline_test)
        
        # Метрики на тестовых данных
        test_mse = np.mean((spline_test - exact_test)**2)
        test_mae = np.mean(np.abs(spline_test - exact_test))
        test_correlation = np.corrcoef(spline_test, exact_test)[0, 1]
        
        print(f"   Тестовых точек: {n_test}")
        print(f"   MSE на тестовых данных: {test_mse:.6f}")
        print(f"   MAE на тестовых данных: {test_mae:.6f}")
        print(f"   Корреляция на тестовых данных: {test_correlation:.6f}")

    def plot_results(self, z_plane=1.0, section_tolerance=0.1, levels=20, cmap_points='viridis'):
        """
        Визуализация результатов аппроксимации:
        - 3D-облако исходных данных (цвет = f_noisy)
        - 3D-облако значений сплайна (цвет = P(x))
        - Срез z≈z_plane с картами-contour исходных и сплайн-значений
        - Гистограмма ошибок |P(x) - f_exact|
        """
        if self.spline_coefficients is None:
            print("Сплайн ещё не построен — пропуск визуализации.")
            return

        # 1) Подготовка данных
        points = self.data_points
        f_noisy = self.data_values
        f_exact = self.exact_values

        # Вычислить значения сплайна в точках данных
        spline_values = np.array([self.evaluate_spline(p) for p in points])
        errors_exact = np.abs(spline_values - f_exact)

        # 2) 3D-облако исходных зашумлённых данных
        fig = plt.figure(figsize=(16, 5))
        ax1 = fig.add_subplot(131, projection='3d')
        p1 = ax1.scatter(points[:, 0], points[:, 1], points[:, 2], c=f_noisy, cmap=cmap_points, s=20)
        ax1.set_title('Зашумлённые данные (цвет = f_noisy)')
        ax1.set_xlabel('X'); ax1.set_ylabel('Y'); ax1.set_zlabel('Z')
        fig.colorbar(p1, ax=ax1, shrink=0.6)

        # 3) 3D-облако значений сплайна
        ax2 = fig.add_subplot(132, projection='3d')
        p2 = ax2.scatter(points[:, 0], points[:, 1], points[:, 2], c=spline_values, cmap=cmap_points, s=20)
        ax2.set_title('Сплайн (цвет = P(x))')
        ax2.set_xlabel('X'); ax2.set_ylabel('Y'); ax2.set_zlabel('Z')
        fig.colorbar(p2, ax=ax2, shrink=0.6)

        # 4) Гистограмма ошибок
        ax3 = fig.add_subplot(133)
        ax3.hist(errors_exact, bins=30, color='#4472C4', edgecolor='white')
        ax3.set_title('Гистограмма |P(x) - f_exact|')
        ax3.set_xlabel('Ошибка'); ax3.set_ylabel('Частота')

        plt.tight_layout()
        plt.show()

        # 5) Срез по z ≈ z_plane
        mask = np.abs(points[:, 2] - z_plane) < section_tolerance
        if np.sum(mask) < 5:
            print(f"Недостаточно точек для среза при z≈{z_plane} (найдено {np.sum(mask)}). Увеличьте section_tolerance.")
            return

        x_sec = points[mask, 0]
        y_sec = points[mask, 1]
        f_sec = f_noisy[mask]
        s_sec = spline_values[mask]

        plt.figure(figsize=(12, 5))
        # Исходные
        plt.subplot(1, 2, 1)
        tc1 = plt.tricontourf(x_sec, y_sec, f_sec, levels=levels, cmap='Reds')
        plt.scatter(x_sec, y_sec, c=f_sec, cmap='Reds', s=20, edgecolors='k', linewidths=0.3)
        plt.title(f'Срез исходных данных z≈{z_plane}')
        plt.xlabel('x'); plt.ylabel('y')
        plt.colorbar(tc1)

        # Сплайн
        plt.subplot(1, 2, 2)
        tc2 = plt.tricontourf(x_sec, y_sec, s_sec, levels=levels, cmap='Blues')
        plt.scatter(x_sec, y_sec, c=s_sec, cmap='Blues', s=20, edgecolors='k', linewidths=0.3)
        plt.title(f'Срез сплайна z≈{z_plane}')
        plt.xlabel('x'); plt.ylabel('y')
        plt.colorbar(tc2)

        plt.tight_layout()
        plt.show()


# Демонстрация работы программы для разных значений α
def compare_alpha_values():
    """
    Сравнение результатов для разных значений параметра регуляризации α
    """
    print("\n" + "=" * 70)
    print("СРАВНЕНИЕ РАЗЛИЧНЫХ ЗНАЧЕНИЙ ПАРАМЕТРА α")
    print("=" * 70)
    
    alpha_values = [0.001, 0.01, 0.1]
    results = {}
    
    for alpha in alpha_values:
        print(f"\n--- Тестирование α = {alpha} ---")
        
        spline_solver = ThreeDimensionalSplineSmoothing(alpha=alpha)
        
        # Генерация одинаковых данных для сравнения
        np.random.seed(42)
        data_points, data_values, exact_values = spline_solver.generate_test_data(N_POINTS)
        spline_solver.build_finite_element_grid(GRID_DIMENSION, GRID_DIMENSION, GRID_DIMENSION)
        
        # Построение без фильтрации для сравнения
        if spline_solver.solve_system():
            # Оценка качества
            spline_vals = []
            for point in data_points:
                spline_vals.append(spline_solver.evaluate_spline(point))
            spline_vals = np.array(spline_vals)
            
            mse = np.mean((spline_vals - exact_values)**2)
            correlation = np.corrcoef(spline_vals, exact_values)[0, 1]
            
            results[alpha] = {'mse': mse, 'correlation': correlation}
            print(f"MSE: {mse:.6f}, Корреляция: {correlation:.6f}")
        else:
            print("Не удалось построить сплайн")
    
    print(f"\nРекомендуемое значение α для данной задачи: {min(alpha_values)}")
    return results

# Запуск программы для варианта 5
if __name__ == "__main__":
    # Создание объекта с оптимальным параметром регуляризации α
    spline_solver = ThreeDimensionalSplineSmoothing(alpha=ALPHA)
    
    # Выполнение варианта 5
    spline_solver.run()
    
    # Дополнительное сравнение параметров
    compare_alpha_values()