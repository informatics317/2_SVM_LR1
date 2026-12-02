import numpy as np

np.set_printoptions(precision=6, suppress=True)

A = np.array([[13.18, 1.47, -1.25, 2.11],
              [-1.38, 11.56, 2.04, -0.93],
              [1.24, -2.17, 12.37, 1.42],
              [2.16, 0.83, -1.54, 10.68]])

b = np.array([21.46, 13.82, 18.95, 16.27])

# Невязка
def residual(A, b, x):
    r = A @ x - b
    return np.linalg.norm(r)


# Анализ матрицы
print("Анализ матрицы")
det = np.linalg.det(A)
print("Определитель det(A) =", round(det, 4))
if abs(det) > 1e-12:
    print("Определитель не равен нулю, значит решение единственное")
else:
    print("Определитель равен нулю, система вырождена")

print("Число обусловленности cond(A) =", round(np.linalg.cond(A), 4))


# Решение через библиотеку (эталон)
x_lib = np.linalg.solve(A, b)
print("\nБиблиотека NumPy: numpy.linalg.solve")
print("Решение:", x_lib)
print("Невязка:", residual(A, b, x_lib))


# Метод Гаусса
def gauss(A, b):
    A = A.copy()
    b = b.copy()
    n = len(b)

    # Прямой ход
    for k in range(n - 1):
        p = k
        for i in range(k + 1, n):
            if abs(A[i][k]) > abs(A[p][k]):
                p = i
        if p != k:
            temp = A[k].copy()
            A[k] = A[p]
            A[p] = temp
            b[k], b[p] = b[p], b[k]

        for i in range(k + 1, n):
            m = A[i][k] / A[k][k]
            for j in range(k, n):
                A[i][j] = A[i][j] - m * A[k][j]
            b[i] = b[i] - m * b[k]

    # Обратный ход
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        s = 0
        for j in range(i + 1, n):
            s = s + A[i][j] * x[j]
        x[i] = (b[i] - s) / A[i][i]
    return x

x_gauss = gauss(A, b)
print("\nМетод Гаусса")
print("Решение:", x_gauss)
print("Невязка:", residual(A, b, x_gauss))
print("Отличие от numpy:", np.max(np.abs(x_gauss - x_lib)))

print()


# Проверка диагонального преобладания (нужно для сходимости итераций)
dominance = True
for i in range(4):
    diag = abs(A[i][i])
    others = 0
    for j in range(4):
        if j != i:
            others = others + abs(A[i][j])
    print("строка", i + 1, ": |a_ii| =", diag, ", сумма остальных =", round(others, 2))
    if diag <= others:
        dominance = False
print("Диагональное преобладание выполнено:", dominance)


# Метод простой итерации
def simple_iteration(A, b, x0, eps, max_iter, show):
    n = len(b)
    # Текущее приближение
    x = x0.copy()

    for k in range(1, max_iter + 1):
        # Новое приближение
        x_new = np.zeros(n)
        for i in range(n):
            s = 0
            for j in range(n):
                if j != i:
                    s = s + A[i][j] * x[j]
            x_new[i] = (b[i] - s) / A[i][i]

        error = np.linalg.norm(x_new - x)
        if show:
            print("k =", k, " x =", x_new, " error =", error)
        x = x_new

        if error < eps:
            return x, k

    print("Точность не достигнута за", max_iter, "итераций")
    return x, max_iter


# Метод Зейделя
def seidel(A, b, x0, eps, max_iter, show):
    n = len(b)
    x = x0.copy()

    for k in range(1, max_iter + 1):
        x_old = x.copy()
        for i in range(n):
            s = 0
            for j in range(n):
                if j != i:
                    s = s + A[i][j] * x[j]
            x[i] = (b[i] - s) / A[i][i]

        error = np.linalg.norm(x - x_old)
        if show:
            print("k =", k, " x =", x, " error =", error)

        if error < eps:
            return x, k

    print("Точность не достигнута за", max_iter, "итераций")
    return x, max_iter


# Начальное приближение
x0 = np.zeros(4)
# Точность
eps = 1e-6

print("\nМетод простой итерации")
x_si, k_si = simple_iteration(A, b, x0, eps, 100, True)
print("Решение:", x_si)
print("Количество итераций:", k_si)
print("Невязка:", residual(A, b, x_si))
print("Отличие от numpy:", np.max(np.abs(x_si - x_lib)))

print("\nМетод Зейделя")
x_se, k_se = seidel(A, b, x0, eps, 100, True)
print("Решение:", x_se)
print("Количество итераций:", k_se)
print("Невязка:", residual(A, b, x_se))
print("Отличие от numpy:", np.max(np.abs(x_se - x_lib)))


# Разные начальные приближения
print("\nРазные начальные приближения (eps = 1e-6)")
starts = {
    "Нули": np.zeros(4),
    "Единицы": np.ones(4),
    "Близко к решению": x_lib + 0.1,
    "Далеко (100, -100, 100, -100)": np.array([100.0, -100.0, 100.0, -100.0]),
}
for name in starts:
    x1, k1 = simple_iteration(A, b, starts[name], eps, 1000, False)
    x2, k2 = seidel(A, b, starts[name], eps, 1000, False)
    print(name)
    print("   Простая итерация:", k1, "итераций, x =", x1, ", невязка =", residual(A, b, x1))
    print("   Зейдель:         ", k2, "итераций, x =", x2, ", невязка =", residual(A, b, x2))


# Разная точность eps
print("\nРазная точность eps")
for e in [1e-2, 1e-4, 1e-6]:
    x1, k1 = simple_iteration(A, b, x0, e, 1000, False)
    x2, k2 = seidel(A, b, x0, e, 1000, False)
    err1 = np.max(np.abs(x1 - x_lib))
    err2 = np.max(np.abs(x2 - x_lib))
    print("eps =", e)
    print("   Простая итерация:", k1, "итераций, погрешность", err1)
    print("   Зейдель:         ", k2, "итераций, погрешность", err2)


# Округление коэффициентов
print("\nОкругление коэффициентов")
for digits in [2, 1, 0]:
    A_r = np.round(A, digits)
    b_r = np.round(b, digits)
    x_r = gauss(A_r, b_r)
    print("Округление до", digits, "знаков:")
    print("   Решение:", x_r)
    print("   Отличие от решения исходной системы:", np.max(np.abs(x_r - x_lib)))


# Итоговая таблица
print("\nИтоговая таблица")
print(f"{'Метод':22s} {'x1':>9s} {'x2':>9s} {'x3':>9s} {'x4':>9s} {'Невязка':>10s}")

results = [
    ("numpy.linalg.solve", x_lib),
    ("Гаусс", x_gauss),
    ("Простая итерация", x_si),
    ("Зейдель", x_se),
]

for name, x in results:
    print(f"{name:22s} {x[0]:9.6f} {x[1]:9.6f} {x[2]:9.6f} {x[3]:9.6f} {residual(A, b, x):10.2e}")

