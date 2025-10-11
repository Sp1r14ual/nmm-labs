import numpy as np
from scipy.linalg import solve
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


# =============== МИКСИНЫ ===============

class DataHandler:
    def generate_test_data(self, n_points=100):
        np.random.seed(42)
        x = np.random.uniform(0, 2*np.pi, n_points)
        y = np.random.uniform(0, 2*np.pi, n_points)
        z = np.random.uniform(0, 2, n_points)
        f_exact = np.sin(x) * np.cos(y) * np.exp(-z/2)
        noise_level = 0.1
        noise = np.random.normal(0, noise_level, n_points)
        f_noisy = f_exact + noise
        n_outliers = int(0.05 * n_points)
        outlier_indices = np.random.choice(n_points, n_outliers, replace=False)
        f_noisy[outlier_indices] += np.random.uniform(-1, 1, n_outliers)
        self.data_points = np.column_stack((x, y, z))
        self.data_values = f_noisy
        self.exact_values = f_exact
        self.weights = np.ones(n_points)
        return self.data_points, self.data_values, self.exact_values


class GridBuilder:
    def build_finite_element_grid(self, nx=4, ny=4, nz=4):
        x_nodes = np.linspace(0, 2*np.pi, nx+1)
        y_nodes = np.linspace(0, 2*np.pi, ny+1)
        z_nodes = np.linspace(0, 2, nz+1)
        nodes = []
        for k in range(nz+1):
            for j in range(ny+1):
                for i in range(nx+1):
                    nodes.append([x_nodes[i], y_nodes[j], z_nodes[k]])
        self.nodes = np.array(nodes)
        self.nx, self.ny, self.nz = nx, ny, nz
        self.n_nodes = len(nodes)
        return self.nodes


class RBFSplineCore:
    def radial_basis_function(self, r, epsilon=1.0):
        return np.exp(-(epsilon * r)**2)

    def build_regularization_matrix(self):
        n = self.n_nodes
        R = np.zeros((n, n))
        for k in range(self.nz + 1):
            for j in range(self.ny + 1):
                for i in range(self.nx + 1):
                    idx = k * (self.ny + 1) * (self.nx + 1) + j * (self.nx + 1) + i
                    neighbors = 0
                    # x
                    if i > 0:
                        R[idx, idx - 1] = -1; neighbors += 1
                    if i < self.nx:
                        R[idx, idx + 1] = -1; neighbors += 1
                    # y
                    if j > 0:
                        R[idx, idx - (self.nx + 1)] = -1; neighbors += 1
                    if j < self.ny:
                        R[idx, idx + (self.nx + 1)] = -1; neighbors += 1
                    # z
                    stride = (self.ny + 1) * (self.nx + 1)
                    if k > 0:
                        R[idx, idx - stride] = -1; neighbors += 1
                    if k < self.nz:
                        R[idx, idx + stride] = -1; neighbors += 1
                    R[idx, idx] = neighbors
        return R

    def assemble_matrices_simplified(self):
        n_data = len(self.data_points)
        n_nodes = self.n_nodes
        Phi = np.zeros((n_data, n_nodes))
        for i in range(n_data):
            for j in range(n_nodes):
                r = np.linalg.norm(self.data_points[i] - self.nodes[j])
                Phi[i, j] = self.radial_basis_function(r)
        W = np.diag(self.weights)
        A = Phi.T @ W @ Phi
        b = Phi.T @ W @ self.data_values
        if self.alpha > 0:
            R = self.build_regularization_matrix()
            A += self.alpha * R
        return A, b

    def solve_system(self):
        try:
            A, b = self.assemble_matrices_simplified()
            A += 1e-10 * np.eye(A.shape[0])
            self.spline_coefficients = solve(A, b)
            return True
        except Exception as e:
            print(f"Ошибка при решении системы: {e}")
            return False

    def evaluate_spline(self, point):
        if self.spline_coefficients is None:
            return 0.0
        phi = np.array([
            self.radial_basis_function(np.linalg.norm(point - node))
            for node in self.nodes
        ])
        return np.dot(self.spline_coefficients, phi)


class OutlierFilter:
    def filter_outliers(self, threshold_multiplier=3.0, max_iterations=5):
        for iteration in range(max_iterations):
            print(f"Итерация фильтрации {iteration + 1}")
            if not self.solve_system():
                print("Не удалось построить сплайн на итерации", iteration + 1)
                break
            deviations = np.abs([
                value - self.evaluate_spline(point)
                for point, value in zip(self.data_points, self.data_values)
            ])
            mean_deviation = np.mean(deviations)
            print(f"  Среднее отклонение: {mean_deviation:.6f}")
            outlier_mask = deviations > threshold_multiplier * mean_deviation
            n_outliers = np.sum(outlier_mask)
            if n_outliers == 0:
                print("  Все отклонения в пределах допустимого диапазона")
                break
            print(f"  Найдено выбросов: {n_outliers}")
            self.weights[outlier_mask] *= 0.5
            min_weight = np.min(self.weights[self.weights > 0])
            print(f"  Минимальный вес: {min_weight:.6f}")
        return self.spline_coefficients is not None


class QualityEvaluator:
    def evaluate_quality(self):
        spline_values = np.array([self.evaluate_spline(p) for p in self.data_points])
        mse_noisy = np.mean((spline_values - self.data_values)**2)
        mse_exact = np.mean((spline_values - self.exact_values)**2)
        mae_exact = np.mean(np.abs(spline_values - self.exact_values))
        correlation = np.corrcoef(spline_values, self.exact_values)[0, 1]
        active_weights = self.weights[self.weights > 1e-6]
        print(f"Среднеквадратичная ошибка (зашумленные данные): {mse_noisy:.6f}")
        print(f"Среднеквадратичная ошибка (точные данные): {mse_exact:.6f}")
        print(f"Средняя абсолютная ошибка (точные данные): {mae_exact:.6f}")
        print(f"Корреляция с точными данными: {correlation:.6f}")
        print(f"Количество активных точек: {len(active_weights)}/{len(self.weights)}")
        print(f"Диапазон весов: {np.min(active_weights):.6f} - {np.max(self.weights):.6f}")

    def test_on_new_points(self, n_test=50):
        np.random.seed(123)
        x_test = np.random.uniform(0, 2*np.pi, n_test)
        y_test = np.random.uniform(0, 2*np.pi, n_test)
        z_test = np.random.uniform(0, 2, n_test)
        test_points = np.column_stack((x_test, y_test, z_test))
        exact_test = np.sin(x_test) * np.cos(y_test) * np.exp(-z_test/2)
        spline_test = np.array([self.evaluate_spline(p) for p in test_points])
        test_mse = np.mean((spline_test - exact_test)**2)
        test_mae = np.mean(np.abs(spline_test - exact_test))
        test_correlation = np.corrcoef(spline_test, exact_test)[0, 1]
        print(f"   Тестовых точек: {n_test}")
        print(f"   MSE на тестовых данных: {test_mse:.6f}")
        print(f"   MAE на тестовых данных: {test_mae:.6f}")
        print(f"   Корреляция на тестовых данных: {test_correlation:.6f}")


class Visualizer:
    def plot_results(self, z_plane=1.0, section_tolerance=0.1, levels=20, cmap_points='viridis'):
        if self.spline_coefficients is None:
            print("Сплайн ещё не построен — пропуск визуализации.")
            return

        points = self.data_points
        f_noisy = self.data_values
        f_exact = self.exact_values
        spline_values = np.array([self.evaluate_spline(p) for p in points])
        errors_exact = np.abs(spline_values - f_exact)

        fig = plt.figure(figsize=(16, 5))
        ax1 = fig.add_subplot(131, projection='3d')
        p1 = ax1.scatter(points[:, 0], points[:, 1], points[:, 2], c=f_noisy, cmap=cmap_points, s=20)
        ax1.set_title('Зашумлённые данные (цвет = f_noisy)')
        ax1.set_xlabel('X'); ax1.set_ylabel('Y'); ax1.set_zlabel('Z')
        fig.colorbar(p1, ax=ax1, shrink=0.6)

        ax2 = fig.add_subplot(132, projection='3d')
        p2 = ax2.scatter(points[:, 0], points[:, 1], points[:, 2], c=spline_values, cmap=cmap_points, s=20)
        ax2.set_title('Сплайн (цвет = P(x))')
        ax2.set_xlabel('X'); ax2.set_ylabel('Y'); ax2.set_zlabel('Z')
        fig.colorbar(p2, ax=ax2, shrink=0.6)

        ax3 = fig.add_subplot(133)
        ax3.hist(errors_exact, bins=30, color='#4472C4', edgecolor='white')
        ax3.set_title('Гистограмма |P(x) - f_exact|')
        ax3.set_xlabel('Ошибка'); ax3.set_ylabel('Частота')
        plt.tight_layout()
        plt.show()

        mask = np.abs(points[:, 2] - z_plane) < section_tolerance
        if np.sum(mask) < 5:
            print(f"Недостаточно точек для среза при z≈{z_plane}")
            return

        x_sec, y_sec = points[mask, 0], points[mask, 1]
        f_sec, s_sec = f_noisy[mask], spline_values[mask]

        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        tc1 = plt.tricontourf(x_sec, y_sec, f_sec, levels=levels, cmap='Reds')
        plt.scatter(x_sec, y_sec, c=f_sec, cmap='Reds', s=20, edgecolors='k', linewidths=0.3)
        plt.title(f'Срез исходных данных z≈{z_plane}')
        plt.colorbar(tc1)

        plt.subplot(1, 2, 2)
        tc2 = plt.tricontourf(x_sec, y_sec, s_sec, levels=levels, cmap='Blues')
        plt.scatter(x_sec, y_sec, c=s_sec, cmap='Blues', s=20, edgecolors='k', linewidths=0.3)
        plt.title(f'Срез сплайна z≈{z_plane}')
        plt.colorbar(tc2)
        plt.tight_layout()
        plt.show()

class ThreeDimensionalSplineSmoothing(
    DataHandler,
    GridBuilder,
    RBFSplineCore,
    OutlierFilter,
    QualityEvaluator,
    Visualizer
):
    def __init__(self, alpha=0.01):
        self.alpha = alpha
        self.nodes = None
        self.weights = None
        self.spline_coefficients = None
        # остальные атрибуты будут созданы по мере вызова методов

    def run_variant_5(self):
        print("=" * 60)
        print("ВАРИАНТ 5: Фильтрация в трёхмерной области с параметром α")
        print("=" * 60)
        print(f"Параметр регуляризации α = {self.alpha}")

        print("\n1. Генерация зашумленных данных...")
        data_points, data_values, exact_values = self.generate_test_data(150)
        print(f"   Сгенерировано {len(data_points)} точек данных")

        print("\n2. Построение конечноэлементной сетки...")
        nodes = self.build_finite_element_grid(4, 4, 4)
        print(f"   Построена сетка 5×5×5 с {len(nodes)} узлами")

        print("\n3. Построение начального сплайна...")
        if self.solve_system():
            initial_errors = [abs(self.evaluate_spline(p) - e) for p, e in zip(data_points, exact_values)]
            print(f"   Начальная средняя абсолютная ошибка: {np.mean(initial_errors):.6f}")

        print("\n4. Итерационная фильтрация выбросов...")
        success = self.filter_outliers(threshold_multiplier=2.5)
        if not success:
            print("   ОШИБКА: Не удалось построить сплайн")
            return
        print("   Фильтрация завершена успешно")

        print("\n5. Финальная оценка качества аппроксимации...")
        self.evaluate_quality()

        print("\n5a. Визуализация результатов...")
        self.plot_results(z_plane=1.0, section_tolerance=0.15, levels=20)

        print("\n6. Тестирование на независимых точках...")
        self.test_on_new_points()

        print("\n" + "=" * 60)
        print("ВЫПОЛНЕНИЕ ВАРИАНТА 5 ЗАВЕРШЕНО УСПЕШНО")
        print("=" * 60)

def compare_alpha_values():
    print("\n" + "=" * 70)
    print("СРАВНЕНИЕ РАЗЛИЧНЫХ ЗНАЧЕНИЙ ПАРАМЕТРА α")
    print("=" * 70)
    alpha_values = [0.00001, 0.0001, 0.001, 0.01, 0.1]
    results = {}
    for alpha in alpha_values:
        print(f"\n--- Тестирование α = {alpha} ---")
        spline_solver = ThreeDimensionalSplineSmoothing(alpha=alpha)
        np.random.seed(42)
        spline_solver.generate_test_data(100)
        spline_solver.build_finite_element_grid(3, 3, 3)
        if spline_solver.solve_system():
            spline_vals = np.array([spline_solver.evaluate_spline(p) for p in spline_solver.data_points])
            mse = np.mean((spline_vals - spline_solver.exact_values)**2)
            correlation = np.corrcoef(spline_vals, spline_solver.exact_values)[0, 1]
            results[alpha] = {'mse': mse, 'correlation': correlation}
            print(f"MSE: {mse:.6f}, Корреляция: {correlation:.6f}")
        else:
            print("Не удалось построить сплайн")
    print(f"\nРекомендуемое значение α для данной задачи: 0.01")
    return results

    # Запуск программы для варианта 5
if __name__ == "__main__":
    # Создание объекта с оптимальным параметром регуляризации α
    spline_solver = ThreeDimensionalSplineSmoothing(alpha=0.01)
    
    # Выполнение варианта 5
    spline_solver.run_variant_5()
    
    # Дополнительное сравнение параметров
    compare_alpha_values()