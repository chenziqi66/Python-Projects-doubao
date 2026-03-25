#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
高级科学计算工具箱
包含：
1. UnitConverter - 单位转换器
2. ErrorAnalysis - 误差分析工具
"""

import sympy
from sympy import symbols, diff, sqrt


class UnitConverter:
    """
    单位转换器
    支持长度、温度等单位的双向转换
    """
    
    # 长度单位转换因子（相对于米）
    LENGTH_UNITS = {
        'm': 1.0,           # 米
        'km': 1000.0,       # 千米
        'cm': 0.01,         # 厘米
        'mm': 0.001,        # 毫米
        'μm': 1e-6,         # 微米
        'nm': 1e-9,         # 纳米
        'ft': 0.3048,       # 英尺
        'in': 0.0254,       # 英寸
        'mi': 1609.344,     # 英里
        'yd': 0.9144,       # 码
        'nmi': 1852.0       # 海里
    }
    
    # 质量单位转换因子（相对于千克）
    MASS_UNITS = {
        'kg': 1.0,          # 千克
        'g': 0.001,         # 克
        'mg': 1e-6,         # 毫克
        'μg': 1e-9,         # 微克
        't': 1000.0,        # 吨
        'lb': 0.45359237,   # 磅
        'oz': 0.028349523,  # 盎司
        'stone': 6.35029    # 英石
    }
    
    # 时间单位转换因子（相对于秒）
    TIME_UNITS = {
        's': 1.0,           # 秒
        'ms': 1e-3,         # 毫秒
        'μs': 1e-6,         # 微秒
        'ns': 1e-9,         # 纳秒
        'min': 60.0,        # 分钟
        'h': 3600.0,        # 小时
        'd': 86400.0,       # 天
        'wk': 604800.0      # 周
    }
    
    def __init__(self, precision=4):
        """
        初始化单位转换器
        :param precision: 结果精度（小数位数）
        """
        self.precision = precision
    
    def celsius_to_fahrenheit(self, c):
        """摄氏度转华氏度"""
        return round(c * 9/5 + 32, self.precision)
    
    def fahrenheit_to_celsius(self, f):
        """华氏度转摄氏度"""
        return round((f - 32) * 5/9, self.precision)
    
    def celsius_to_kelvin(self, c):
        """摄氏度转开尔文"""
        return round(c + 273.15, self.precision)
    
    def kelvin_to_celsius(self, k):
        """开尔文转摄氏度"""
        return round(k - 273.15, self.precision)
    
    def fahrenheit_to_kelvin(self, f):
        """华氏度转开尔文"""
        return self.celsius_to_kelvin(self.fahrenheit_to_celsius(f))
    
    def kelvin_to_fahrenheit(self, k):
        """开尔文转华氏度"""
        return self.celsius_to_fahrenheit(self.kelvin_to_celsius(k))
    
    def convert_length(self, value, from_unit, to_unit):
        """
        长度单位转换
        :param value: 数值
        :param from_unit: 源单位
        :param to_unit: 目标单位
        :return: 转换后的值
        """
        if from_unit not in self.LENGTH_UNITS:
            raise ValueError(f"不支持的长度单位: {from_unit}")
        if to_unit not in self.LENGTH_UNITS:
            raise ValueError(f"不支持的长度单位: {to_unit}")
        
        # 先转换为米，再转换为目标单位
        meters = value * self.LENGTH_UNITS[from_unit]
        result = meters / self.LENGTH_UNITS[to_unit]
        return round(result, self.precision)
    
    def convert_mass(self, value, from_unit, to_unit):
        """质量单位转换"""
        if from_unit not in self.MASS_UNITS:
            raise ValueError(f"不支持的质量单位: {from_unit}")
        if to_unit not in self.MASS_UNITS:
            raise ValueError(f"不支持的质量单位: {to_unit}")
        
        kg = value * self.MASS_UNITS[from_unit]
        result = kg / self.MASS_UNITS[to_unit]
        return round(result, self.precision)
    
    def convert_time(self, value, from_unit, to_unit):
        """时间单位转换"""
        if from_unit not in self.TIME_UNITS:
            raise ValueError(f"不支持的时间单位: {from_unit}")
        if to_unit not in self.TIME_UNITS:
            raise ValueError(f"不支持的时间单位: {to_unit}")
        
        seconds = value * self.TIME_UNITS[from_unit]
        result = seconds / self.TIME_UNITS[to_unit]
        return round(result, self.precision)
    
    def get_supported_units(self, unit_type='all'):
        """获取支持的单位列表"""
        if unit_type == 'length':
            return list(self.LENGTH_UNITS.keys())
        elif unit_type == 'mass':
            return list(self.MASS_UNITS.keys())
        elif unit_type == 'time':
            return list(self.TIME_UNITS.keys())
        elif unit_type == 'temperature':
            return ['C', 'F', 'K']
        else:
            return {
                'length': list(self.LENGTH_UNITS.keys()),
                'mass': list(self.MASS_UNITS.keys()),
                'time': list(self.TIME_UNITS.keys()),
                'temperature': ['C', 'F', 'K']
            }


class ErrorAnalysis:
    """
    误差分析工具
    支持绝对误差、相对误差和误差传播分析
    """
    
    def __init__(self):
        pass
    
    @staticmethod
    def absolute_error(measured, true):
        """
        计算绝对误差
        :param measured: 测量值
        :param true: 真实值
        :return: 绝对误差
        """
        return abs(measured - true)
    
    @staticmethod
    def relative_error(measured, true, percentage=False):
        """
        计算相对误差
        :param measured: 测量值
        :param true: 真实值
        :param percentage: 是否以百分比形式返回
        :return: 相对误差
        """
        if true == 0:
            raise ValueError("真实值不能为零")
        rel_err = abs((measured - true) / true)
        return rel_err * 100 if percentage else rel_err
    
    @staticmethod
    def error_propagation(func, variables, values, errors):
        """
        误差传播分析（基于偏导数）
        :param func: 函数表达式（SymPy表达式）
        :param variables: 变量列表（SymPy符号）
        :param values: 各变量的测量值
        :param errors: 各变量的绝对误差
        :return: 函数值的绝对误差
        """
        if len(variables) != len(values) or len(variables) != len(errors):
            raise ValueError("变量、值和误差的数量必须一致")
        
        # 计算偏导数
        partial_derivatives = []
        for var in variables:
            partial_derivatives.append(diff(func, var))
        
        # 代入变量值计算偏导数值
        subs_dict = dict(zip(variables, values))
        pd_values = [pd.subs(subs_dict).evalf() for pd in partial_derivatives]
        
        # 计算误差传播（方差法）
        error_squared = sum((float(pdv) * err) ** 2 for pdv, err in zip(pd_values, errors))
        total_error = sqrt(error_squared)
        
        return float(total_error)
    
    @staticmethod
    def error_propagation_relative(func, variables, values, errors):
        """
        计算相对误差传播
        :param func: 函数表达式（SymPy表达式）
        :param variables: 变量列表（SymPy符号）
        :param values: 各变量的测量值
        :param errors: 各变量的绝对误差
        :return: (函数值, 绝对误差, 相对误差)
        """
        # 计算函数值
        subs_dict = dict(zip(variables, values))
        func_value = float(func.subs(subs_dict).evalf())
        
        # 计算绝对误差
        abs_error = ErrorAnalysis.error_propagation(func, variables, values, errors)
        
        # 计算相对误差
        rel_error = abs_error / abs(func_value) if func_value != 0 else float('inf')
        
        return func_value, abs_error, rel_error


def demo_unit_converter():
    """演示单位转换器"""
    print("=" * 60)
    print(" UnitConverter - 单位转换器演示")
    print("=" * 60)
    
    uc = UnitConverter(precision=4)
    
    # 温度转换演示
    print("\n--- 温度转换 ---")
    c = 25
    print(f"{c}°C = {uc.celsius_to_fahrenheit(c)}°F")
    print(f"{c}°C = {uc.celsius_to_kelvin(c)}K")
    
    f = 98.6
    print(f"\n{f}°F = {uc.fahrenheit_to_celsius(f)}°C")
    print(f"{f}°F = {uc.fahrenheit_to_kelvin(f)}K")
    
    k = 300
    print(f"\n{k}K = {uc.kelvin_to_celsius(k)}°C")
    print(f"{k}K = {uc.kelvin_to_fahrenheit(k)}°F")
    
    # 长度转换演示
    print("\n--- 长度转换 ---")
    print("支持的长度单位:", uc.get_supported_units('length'))
    
    meters = 1000
    print(f"\n{meters} 米 = {uc.convert_length(meters, 'm', 'km')} 千米")
    print(f"{meters} 米 = {uc.convert_length(meters, 'm', 'ft')} 英尺")
    print(f"{meters} 米 = {uc.convert_length(meters, 'm', 'mi')} 英里")
    
    miles = 26.2  # 马拉松距离
    print(f"\n{miles} 英里 = {uc.convert_length(miles, 'mi', 'km')} 千米")
    
    # 质量转换演示
    print("\n--- 质量转换 ---")
    print("支持的质量单位:", uc.get_supported_units('mass'))
    
    kg = 80
    print(f"\n{kg} 千克 = {uc.convert_mass(kg, 'kg', 'lb')} 磅")
    print(f"{kg} 千克 = {uc.convert_mass(kg, 'kg', 'oz')} 盎司")
    
    # 时间转换演示
    print("\n--- 时间转换 ---")
    print("支持的时间单位:", uc.get_supported_units('time'))
    
    hours = 24
    print(f"\n{hours} 小时 = {uc.convert_time(hours, 'h', 'min')} 分钟")
    print(f"{hours} 小时 = {uc.convert_time(hours, 'h', 'd')} 天")
    print(f"{hours} 小时 = {uc.convert_time(hours, 'h', 's')} 秒")


def demo_error_analysis():
    """演示误差分析工具"""
    print("\n" + "=" * 60)
    print(" ErrorAnalysis - 误差分析工具演示")
    print("=" * 60)
    
    ea = ErrorAnalysis()
    
    # 绝对误差和相对误差演示
    print("\n--- 绝对误差和相对误差 ---")
    true_value = 100.0
    measured_value = 98.5
    
    abs_err = ea.absolute_error(measured_value, true_value)
    rel_err = ea.relative_error(measured_value, true_value)
    rel_err_pct = ea.relative_error(measured_value, true_value, percentage=True)
    
    print(f"真实值: {true_value}")
    print(f"测量值: {measured_value}")
    print(f"绝对误差: {abs_err}")
    print(f"相对误差: {rel_err:.6f}")
    print(f"相对误差(百分比): {rel_err_pct:.4f}%")
    
    # 误差传播分析演示
    print("\n--- 误差传播分析 ---")
    
    # 例1: 矩形面积计算的误差传播
    print("\n例1: 矩形面积 A = w * h")
    w, h = symbols('w h')
    A = w * h
    
    # 测量值和误差
    width = 5.0      # 宽度测量值
    height = 3.0     # 高度测量值
    width_err = 0.1  # 宽度误差
    height_err = 0.1 # 高度误差
    
    variables = [w, h]
    values = [width, height]
    errors = [width_err, height_err]
    
    area_val, area_err_abs, area_err_rel = ea.error_propagation_relative(A, variables, values, errors)
    
    print(f"宽度 w = {width} ± {width_err}")
    print(f"高度 h = {height} ± {height_err}")
    print(f"面积 A = {area_val:.4f} ± {area_err_abs:.4f}")
    print(f"相对误差: {area_err_rel*100:.4f}%")
    
    # 例2: 单摆周期计算的误差传播
    print("\n例2: 单摆周期 T = 2π√(L/g)")
    L, g = symbols('L g')
    from sympy import pi, sqrt
    T = 2 * pi * sqrt(L / g)
    
    # 测量值和误差
    length = 1.0      # 摆长 (米)
    gravity = 9.8     # 重力加速度 (m/s²)
    length_err = 0.01 # 摆长误差
    gravity_err = 0.1 # 重力加速度误差
    
    variables = [L, g]
    values = [length, gravity]
    errors = [length_err, gravity_err]
    
    period_val, period_err_abs, period_err_rel = ea.error_propagation_relative(T, variables, values, errors)
    
    print(f"摆长 L = {length} ± {length_err} m")
    print(f"重力加速度 g = {gravity} ± {gravity_err} m/s^2")
    print(f"周期 T = {period_val:.4f} ± {period_err_abs:.4f} s")
    print(f"相对误差: {period_err_rel*100:.4f}%")
    
    # 例3: 速度计算 v = s/t
    print("\n例3: 速度计算 v = s/t")
    s, t = symbols('s t')
    v = s / t
    
    # 测量值和误差
    distance = 100.0   # 距离 (米)
    time = 10.0        # 时间 (秒)
    s_err = 0.5        # 距离误差
    t_err = 0.1        # 时间误差
    
    variables = [s, t]
    values = [distance, time]
    errors = [s_err, t_err]
    
    v_val, v_err_abs, v_err_rel = ea.error_propagation_relative(v, variables, values, errors)
    
    print(f"距离 s = {distance} ± {s_err} m")
    print(f"时间 t = {time} ± {t_err} s")
    print(f"速度 v = {v_val:.4f} ± {v_err_abs:.4f} m/s")
    print(f"相对误差: {v_err_rel*100:.4f}%")


def main():
    """主函数"""
    demo_unit_converter()
    demo_error_analysis()
    
    print("\n" + "=" * 60)
    print(" 工具箱演示完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()