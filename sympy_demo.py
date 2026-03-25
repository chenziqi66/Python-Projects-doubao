#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SymPy科学计算基础演示脚本
展示SymPy的核心功能：符号运算、微积分、线性代数、方程求解、物理学应用和可视化
"""

import sympy
from sympy import *
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# 初始化打印设置，使数学表达式更美观
init_printing(use_unicode=True)

def print_separator(title):
    """打印分隔线和标题"""
    print("\n" + "=" * 60)
    print(f" {title} ")
    print("=" * 60)

def demo_symbolic_basics():
    """符号运算基础演示"""
    print_separator("1. 符号运算基础")
    
    # 定义符号变量
    print("\n--- 符号变量定义 ---")
    x, y, z = symbols('x y z')
    a, b, c = symbols('a b c')
    print(f"定义符号变量: x = {x}, y = {y}, z = {z}")
    print(f"定义符号常量: a = {a}, b = {b}, c = {c}")
    
    # 代数运算
    print("\n--- 代数运算 ---")
    expr1 = x + y
    expr2 = x * y
    expr3 = x**2 + 2*x*y + y**2
    print(f"x + y = {expr1}")
    print(f"x * y = {expr2}")
    print(f"x² + 2xy + y² = {expr3}")
    
    # 表达式简化
    print("\n--- 表达式简化 ---")
    expr4 = sin(x)**2 + cos(x)**2
    print(f"sin²(x) + cos²(x) = {expr4}")
    print(f"简化后: {simplify(expr4)}")
    
    expr5 = (x**3 + x**2 - x - 1)/(x**2 + 2*x + 1)
    print(f"\n原始表达式: (x³ + x² - x - 1)/(x² + 2x + 1)")
    print(f"简化后: {simplify(expr5)}")
    
    # 展开和因式分解
    print("\n--- 展开和因式分解 ---")
    expr6 = (x + 1)**5
    print(f"(x + 1)⁵ 展开后: {expand(expr6)}")
    
    expr7 = x**3 - 6*x**2 + 11*x - 6
    print(f"\nx³ - 6x² + 11x - 6 因式分解后: {factor(expr7)}")
    
    # 代入求值
    print("\n--- 代入求值 ---")
    expr8 = x**2 + 2*x + 1
    print(f"表达式: {expr8}")
    print(f"当 x = 2 时, 值为: {expr8.subs(x, 2)}")
    print(f"当 x = a 时, 值为: {expr8.subs(x, a)}")
    print(f"当 x = 1.5 时, 浮点值为: {expr8.subs(x, 1.5).evalf()}")

def demo_calculus():
    """微积分计算演示"""
    print_separator("2. 微积分计算")
    
    x, y, t = symbols('x y t')
    
    # 极限计算
    print("\n--- 极限计算 ---")
    lim1 = limit(sin(x)/x, x, 0)
    print(f"lim(x→0) sin(x)/x = {lim1}")
    
    lim2 = limit(1/x, x, 0, dir='+')
    print(f"lim(x→0+) 1/x = {lim2}")
    
    lim3 = limit(1/x, x, 0, dir='-')
    print(f"lim(x→0-) 1/x = {lim3}")
    
    lim4 = limit((1 + 1/x)**x, x, oo)
    print(f"lim(x→∞) (1 + 1/x)^x = {lim4}")
    
    # 导数计算
    print("\n--- 导数计算 ---")
    f = x**3 + sin(x)
    df = diff(f, x)
    print(f"f(x) = x³ + sin(x)")
    print(f"f'(x) = {df}")
    
    # 高阶导数
    d2f = diff(f, x, 2)
    print(f"f''(x) = {d2f}")
    
    # 偏导数
    g = x**2 * y + y**3
    dg_dx = diff(g, x)
    dg_dy = diff(g, y)
    print(f"\ng(x, y) = x²y + y³")
    print(f"∂g/∂x = {dg_dx}")
    print(f"∂g/∂y = {dg_dy}")
    
    # 积分计算
    print("\n--- 积分计算 ---")
    # 不定积分
    int1 = integrate(x**2, x)
    print(f"∫x² dx = {int1} + C")
    
    int2 = integrate(sin(x), x)
    print(f"∫sin(x) dx = {int2} + C")
    
    # 定积分
    int3 = integrate(x**2, (x, 0, 1))
    print(f"\n∫₀¹ x² dx = {int3}")
    
    int4 = integrate(sin(x), (x, 0, pi))
    print(f"∫₀^π sin(x) dx = {int4}")
    
    # 反常积分
    int5 = integrate(exp(-x), (x, 0, oo))
    print(f"\n∫₀^∞ e^(-x) dx = {int5}")
    
    # 级数求和
    print("\n--- 级数求和 ---")
    n = symbols('n')
    s1 = summation(1/n**2, (n, 1, oo))
    print(f"Σₙ=1^∞ 1/n² = {s1}")
    
    s2 = summation(x**n/factorial(n), (n, 0, oo))
    print(f"Σₙ=0^∞ xⁿ/n! = {s2}")

def demo_linear_algebra():
    """线性代数演示"""
    print_separator("3. 线性代数")
    
    x, y, z = symbols('x y z')
    
    # 创建矩阵
    print("\n--- 矩阵创建 ---")
    A = Matrix([[1, 2], [3, 4]])
    B = Matrix([[5, 6], [7, 8]])
    print(f"矩阵 A:\n{A}")
    print(f"矩阵 B:\n{B}")
    
    # 矩阵运算
    print("\n--- 矩阵运算 ---")
    print(f"A + B:\n{A + B}")
    print(f"A * B:\n{A * B}")
    print(f"A * 2:\n{A * 2}")
    
    # 行列式
    print("\n--- 行列式 ---")
    det_A = A.det()
    print(f"det(A) = {det_A}")
    
    det_B = B.det()
    print(f"det(B) = {det_B}")
    
    # 逆矩阵
    print("\n--- 逆矩阵 ---")
    try:
        A_inv = A.inv()
        print(f"A 的逆矩阵:\n{A_inv}")
        print(f"验证 A * A⁻¹:\n{simplify(A * A_inv)}")
    except Exception as e:
        print(f"矩阵不可逆: {e}")
    
    # 转置矩阵
    print("\n--- 转置矩阵 ---")
    print(f"A 的转置:\n{A.T}")
    
    # 特征值和特征向量
    print("\n--- 特征值和特征向量 ---")
    C = Matrix([[3, 1], [1, 3]])
    print(f"矩阵 C:\n{C}")
    
    eigenvals = C.eigenvals()
    print(f"特征值: {eigenvals}")
    
    eigenvects = C.eigenvects()
    print("\n特征向量:")
    for val, mult, vecs in eigenvects:
        for vec in vecs:
            print(f"特征值 {val} 对应的特征向量: {vec.T}")
    
    # 矩阵的秩
    print("\n--- 矩阵的秩 ---")
    D = Matrix([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    print(f"矩阵 D:\n{D}")
    print(f"rank(D) = {D.rank()}")
    
    # 解线性方程组 Ax = b
    print("\n--- 解线性方程组 Ax = b ---")
    A_sys = Matrix([[1, 2], [3, 4]])
    b_sys = Matrix([5, 11])
    print(f"系数矩阵 A:\n{A_sys}")
    print(f"常数向量 b:\n{b_sys}")
    
    solution = A_sys.solve(b_sys)
    print(f"解 x:\n{solution}")
    
    # 验证解
    print(f"验证 Ax = b: {simplify(A_sys * solution)}")

def demo_equation_solving():
    """方程求解演示"""
    print_separator("4. 方程求解")
    
    x, y, z, t = symbols('x y z t')
    
    # 代数方程求解
    print("\n--- 代数方程求解 ---")
    # 一次方程
    eq1 = Eq(2*x + 1, 5)
    sol1 = solve(eq1, x)
    print(f"方程 2x + 1 = 5 的解: {sol1}")
    
    # 二次方程
    eq2 = Eq(x**2 - 5*x + 6, 0)
    sol2 = solve(eq2, x)
    print(f"\n方程 x² - 5x + 6 = 0 的解: {sol2}")
    
    # 三次方程
    eq3 = Eq(x**3 - 6*x**2 + 11*x - 6, 0)
    sol3 = solve(eq3, x)
    print(f"\n方程 x³ - 6x² + 11x - 6 = 0 的解: {sol3}")
    
    # 符号解方程
    a, b, c = symbols('a b c')
    eq4 = Eq(a*x**2 + b*x + c, 0)
    sol4 = solve(eq4, x)
    print(f"\n方程 ax² + bx + c = 0 的通解:")
    for i, s in enumerate(sol4):
        print(f"  x{i+1} = {s}")
    
    # 方程组求解
    print("\n--- 方程组求解 ---")
    eq5 = Eq(x + y, 5)
    eq6 = Eq(2*x - y, 1)
    sol5 = solve((eq5, eq6), (x, y))
    print(f"方程组:")
    print(f"  x + y = 5")
    print(f"  2x - y = 1")
    print(f"解: {sol5}")
    
    # 非线性方程组
    print("\n--- 非线性方程组 ---")
    eq7 = Eq(x**2 + y**2, 25)
    eq8 = Eq(x - y, 1)
    sol6 = solve((eq7, eq8), (x, y))
    print(f"方程组:")
    print(f"  x² + y² = 25")
    print(f"  x - y = 1")
    print(f"解: {sol6}")
    
    # 微分方程求解
    print("\n--- 微分方程求解 ---")
    f = Function('f')
    
    # 一阶常微分方程: f'(x) + f(x) = 0
    ode1 = Eq(f(t).diff(t) + f(t), 0)
    sol_ode1 = dsolve(ode1, f(t))
    print(f"\n微分方程 f'(t) + f(t) = 0 的通解:")
    print(f"  {sol_ode1}")
    
    # 二阶常微分方程: f''(x) + f(x) = 0
    ode2 = Eq(f(t).diff(t, 2) + f(t), 0)
    sol_ode2 = dsolve(ode2, f(t))
    print(f"\n微分方程 f''(t) + f(t) = 0 的通解:")
    print(f"  {sol_ode2}")
    
    # 非齐次微分方程: f''(x) - 4f(x) = e^(2x)
    ode3 = Eq(f(t).diff(t, 2) - 4*f(t), exp(2*t))
    sol_ode3 = dsolve(ode3, f(t))
    print(f"\n微分方程 f''(t) - 4f(t) = e^(2t) 的通解:")
    print(f"  {sol_ode3}")

def demo_physics_applications():
    """物理学应用演示"""
    print_separator("5. 物理学应用")
    
    x, t, m, k, omega, A, phi, hbar = symbols('x t m k omega A phi hbar')
    
    # 经典力学 - 弹簧振子
    print("\n--- 经典力学：弹簧振子 ---")
    
    # 定义运动方程
    omega = sqrt(k/m)
    print(f"角频率 ω = √(k/m) = {omega}")
    
    # 位移、速度、加速度
    x_t = A * cos(omega * t + phi)
    v_t = diff(x_t, t)
    a_t = diff(x_t, t, 2)
    
    print(f"\n位移 x(t) = A cos(ωt + φ) = {x_t}")
    print(f"速度 v(t) = dx/dt = {v_t}")
    print(f"加速度 a(t) = d²x/dt² = {a_t}")
    
    # 验证简谐运动方程: a = -ω²x
    print(f"\n验证简谐运动方程 a + ω²x = {simplify(a_t + omega**2 * x_t)}")
    
    # 能量分析
    V = Rational(1, 2) * k * x_t**2  # 势能
    T = Rational(1, 2) * m * v_t**2  # 动能
    E = simplify(V + T)  # 总能量
    
    print(f"\n势能 V(t) = {simplify(V)}")
    print(f"动能 T(t) = {simplify(T)}")
    print(f"总能量 E = {E}")
    print(f"验证能量守恒 dE/dt = {simplify(diff(E, t))}")
    
    # 量子力学 - 一维无限深势阱
    print("\n--- 量子力学：一维无限深势阱 ---")
    
    n = symbols('n', positive=True, integer=True)
    a = symbols('a', positive=True)  # 势阱宽度
    
    # 定态波函数
    psi_n = sqrt(2/a) * sin(n * pi * x / a)
    print(f"定态波函数 ψₙ(x) = {psi_n}")
    
    # 能量本征值
    E_n = (n**2 * pi**2 * hbar**2) / (2 * m * a**2)
    print(f"\n能量本征值 Eₙ = {E_n}")
    
    # 计算基态(n=1)和第一激发态(n=2)的能量差
    delta_E = simplify(E_n.subs(n, 2) - E_n.subs(n, 1))
    print(f"\n基态和第一激发态能量差 ΔE = {delta_E}")
    
    # 验证波函数归一化 (符号积分可能需要很长时间，这里只展示)
    print(f"\n波函数归一化条件: ∫₀ᵃ |ψₙ(x)|² dx = 1")
    print(f"可验证: {simplify(integrate(psi_n**2, (x, 0, a)))}")

def demo_visualization():
    """数据可视化演示"""
    print_separator("6. 数据可视化")
    
    x = symbols('x')
    
    # 2D 函数绘图
    print("\n--- 2D 函数绘图 ---")
    print("正在绘制 f(x) = sin(x), g(x) = cos(x), h(x) = tan(x) ...")
    
    # 转换为数值函数
    f = lambdify(x, sin(x), 'numpy')
    g = lambdify(x, cos(x), 'numpy')
    h = lambdify(x, tan(x), 'numpy')
    
    x_vals = np.linspace(-2*np.pi, 2*np.pi, 1000)
    
    plt.figure(figsize=(12, 8))
    plt.plot(x_vals, f(x_vals), label='sin(x)', linewidth=2)
    plt.plot(x_vals, g(x_vals), label='cos(x)', linewidth=2)
    plt.plot(x_vals, h(x_vals), label='tan(x)', linewidth=2, alpha=0.7)
    
    plt.ylim(-5, 5)
    plt.grid(True)
    plt.legend(fontsize=12)
    plt.title('三角函数图像', fontsize=14)
    plt.xlabel('x', fontsize=12)
    plt.ylabel('y', fontsize=12)
    plt.savefig('trigonometric_functions.png', dpi=300, bbox_inches='tight')
    print("图像已保存为 trigonometric_functions.png")
    
    # 多项式函数绘图
    print("\n--- 多项式函数绘图 ---")
    print("正在绘制 f(x) = x³ - 6x² + 11x - 6 ...")
    
    poly = lambdify(x, x**3 - 6*x**2 + 11*x - 6, 'numpy')
    x_poly = np.linspace(0, 4, 100)
    
    plt.figure(figsize=(10, 6))
    plt.plot(x_poly, poly(x_poly), 'r-', linewidth=2, label='f(x) = x³ - 6x² + 11x - 6')
    plt.scatter([1, 2, 3], [0, 0, 0], color='blue', s=100, zorder=5, label='根: x=1, 2, 3')
    
    plt.grid(True)
    plt.legend(fontsize=12)
    plt.title('三次多项式图像', fontsize=14)
    plt.xlabel('x', fontsize=12)
    plt.ylabel('f(x)', fontsize=12)
    plt.savefig('polynomial_plot.png', dpi=300, bbox_inches='tight')
    print("图像已保存为 polynomial_plot.png")
    
    # 3D 函数绘图
    print("\n--- 3D 函数绘图 ---")
    print("正在绘制 f(x, y) = sin(√(x² + y²)) ...")
    
    X, Y = np.meshgrid(np.linspace(-5, 5, 100), np.linspace(-5, 5, 100))
    R = np.sqrt(X**2 + Y**2)
    Z = np.sin(R)
    
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    surf = ax.plot_surface(X, Y, Z, cmap='viridis', edgecolor='none', alpha=0.8)
    fig.colorbar(surf, shrink=0.5, aspect=5)
    
    ax.set_title('3D 曲面图: f(x, y) = sin(√(x² + y²))', fontsize=14)
    ax.set_xlabel('X', fontsize=12)
    ax.set_ylabel('Y', fontsize=12)
    ax.set_zlabel('Z', fontsize=12)
    plt.savefig('3d_surface_plot.png', dpi=300, bbox_inches='tight')
    print("图像已保存为 3d_surface_plot.png")
    
    # 等高线图
    print("\n--- 等高线图 ---")
    print("正在绘制等高线图 ...")
    
    plt.figure(figsize=(10, 8))
    contour = plt.contour(X, Y, Z, 20, cmap='viridis')
    plt.clabel(contour, inline=True, fontsize=8)
    plt.colorbar(contour)
    
    plt.title('等高线图', fontsize=14)
    plt.xlabel('X', fontsize=12)
    plt.ylabel('Y', fontsize=12)
    plt.savefig('contour_plot.png', dpi=300, bbox_inches='tight')
    print("图像已保存为 contour_plot.png")
    
    plt.close('all')
    print("\n所有图像生成完成!")

def main():
    """主函数，运行所有演示"""
    print("=" * 60)
    print(" SymPy 科学计算基础演示")
    print("=" * 60)
    
    # 运行所有演示模块
    demo_symbolic_basics()
    demo_calculus()
    demo_linear_algebra()
    demo_equation_solving()
    demo_physics_applications()
    demo_visualization()
    
    print("\n" + "=" * 60)
    print(" 演示完成!")
    print("=" * 60)

if __name__ == "__main__":
    main()