"""
Сравнение аналитического решения задачи Коши

    y'' + a*y' = b,   y(x0) = y0,   y'(x0) = v0

с разностными схемами (7) и (9).
"""

import argparse
import timeit
from dataclasses import dataclass, fields
from abc import ABC, abstractmethod
from typing import Callable
from unicodedata import name

import matplotlib.pyplot as plt
import numpy as np

EPS = 1e-14


# ==========================================
# Постановка задачи
# ==========================================

@dataclass(frozen=True)
class Problem:
    a: float
    b: float
    y0: float
    v0: float
    x0: float = 0.0
    x_end: float = 5.0
    A: float = 0.0

    @property
    def has_damping(self) -> bool:
        return abs(self.a) > EPS

    def exact(self, x: np.ndarray) -> np.ndarray:
        """Аналитическое решение."""
        a, b, y0, v0 = self.a, self.b, self.y0, self.v0

        t = x - self.x0
        if self.has_damping:
            return y0 + (v0 - b / a) / a * (1 - np.exp(-a * t)) + b / a * t
        return y0 + v0 * t + b * t**2 / 2

    def second_derivative_at_start(self) -> float:
        """y''(x0) = b - a*y'(x0), выражено из самого ОДУ."""
        return self.b - self.a * self.v0
    def a_at_start(self, h: float) -> float:
        """Первый расчет a"""
        return (self.b ** 2 * h ** 2) / 2

@dataclass(frozen=True)
class SolutionScheme(ABC):
    problem: Problem

    @abstractmethod
    def solve(self, x: np.ndarray) -> np.ndarray:
        """Каждая схема обязана это реализовать."""    

    @abstractmethod
    def name(self) -> str:
        """Каждая схема обязана это реализовать."""    

def make_grid(problem: Problem, h: float) -> np.ndarray:
    n = round((problem.x_end - problem.x0) / h)
    return np.linspace(problem.x0, problem.x_end, n + 1)

class Scheme9(SolutionScheme):
    def solve(self, x):
        """
        Одношаговая схема (9): переносим одновременно y и y'.
        Если A не задано, то возвращаемся к линейному уравнению, представленному в аналитическом решении.
        Если же A задано, то исходное уравнение становится нелинейным: y'' + A * |y'|*y' = b, и схема (9) решает его.
        """
        p = self.problem

        y = np.empty_like(x)
        y[0] = p.y0
        v = p.v0  # текущее приближение y'

        A_ = int(p.A == 0) 
        A = p.a_at_start(x[1] - x[0]) if p.A != 0 else p.a # начальное приближение A

        for i, dx in enumerate(np.diff(x), start=1):
            if p.has_damping:
                c = p.b / A
                y[i] = y[i - 1] + c * dx + (v - c) / A * (1 - np.exp(-A * dx))
                v = (v - c) * np.exp(-A * dx) + c
                """
                при A_ = 1, то есть при A не задано, то A = v * p.A, что соответствует линейному уравнению. Используется для отлаживания.
                """
                A = p.a * A_ + abs(v) * p.A 
            else:
                y[i] = y[i - 1] + v * dx + p.b * dx**2 / 2
                v = v + p.b * dx

        return y

    def name(self):
        if self.problem.A != 0:
            return "Разностная схема (9) для y'' + A*|y'|*y' = b"
        return "Разностная схема (9) для y'' + a*y' = b"

class Scheme7(SolutionScheme):
    def solve(self, x):
        """Трёхточечная схема (7). Нужен стартовый y[1] из ряда Тейлора.
        dx = np.diff(x)
        y = np.empty_like(x)
        y[0] = p.y0
        y[1] = p.y0 + dx[0] * p.v0 + dx[0] ** 2 / 2 * p.second_derivative_at_start()

        for i in range(1, len(x) - 1):
            dy = y[i] - y[i - 1]
            dx_prev, dx_next = dx[i - 1], dx[i]

            if p.has_damping:
                ratio = (np.exp(-p.a * dx_next) - 1) / (1 - np.exp(p.a * dx_prev))
                c = p.b / p.a
                y[i + 1] = y[i] + (dy - c * dx_prev) * ratio + c * dx_next
            else:
                # предел формулы выше при a -> 0
                y[i + 1] = y[i] + dy * dx_next / dx_prev + p.b * dx_next * (dx_next + dx_prev) / 2

        return y
        """
        raise NotImplementedError("Scheme7 is not implemented yet.")

    def name(self):
        if self.problem.A != 0:
            return "Разностная схема (9) для y'' + A*|y'|*y' = b"
        return "Разностная схема (9) для y'' + a*y' = b"
    
# ==========================================
# Разностные схемы
# Каждая схема: (problem, x) -> y на сетке x
# ==========================================

Scheme = Callable[[Problem, np.ndarray], np.ndarray]

#def scheme_7(p: Problem, x: np.ndarray) -> np.ndarray:


# ==========================================
# Анализ
# ==========================================

def pow10(x: float, digits: int = 3) -> str:
    """Число в степенной записи: 8.882e-16 -> '8.882·10^-16'."""
    if x == 0:
        return "0"
    mantissa, exp = f"{x:.{digits}e}".split("e")
    return f"{mantissa}·10^{int(exp)}"


def pow10_latex(x: float, digits: int = 3) -> str:
    """То же в LaTeX: 8.882e-16 -> '$8.882 \\cdot 10^{-16}$'."""
    if x == 0:
        return "$0$"
    mantissa, exp = f"{x:.{digits}e}".split("e")
    return rf"${mantissa} \cdot 10^{{{int(exp)}}}$"


def _md(text: str) -> str:
    """Экранирует символы, которые Markdown понял бы как разметку (* — курсив, | — граница ячейки)."""
    return text.replace("*", r"\*").replace("|", r"\|")


def max_error(y: np.ndarray, y_exact: np.ndarray) -> float:
    return float(np.max(np.abs(y - y_exact)))


def solve_all(problem: Problem, schemes: list[Scheme], h: float) -> tuple[np.ndarray, np.ndarray, list[tuple[str, np.ndarray]]]:
    """Возвращает сетку x, точное решение и для каждой схемы кортеж (имя, y)."""
    x = make_grid(problem, h)
    return x, problem.exact(x), [(s.name(), s.solve(x)) for s in schemes]

def solve_all_schemes(problem: Problem, schemes: list[Scheme], h: float) -> tuple[np.ndarray, list[tuple[str, np.ndarray]]]:
    """Возвращает сетку x и для каждой схемы кортеж (имя, y). Точное решение не нужно —
    подходит для нелинейного уравнения."""
    x = make_grid(problem, h)
    return x, [(s.name(), s.solve(x)) for s in schemes]


def run_time(scheme: Scheme, x: np.ndarray, number: int = 10, repeat: int = 5) -> float:
    """Время одного расчёта схемой, с. Берём минимум из repeat серий по number запусков,
    чтобы отсечь фоновые помехи ОС."""
    return min(timeit.repeat(lambda: scheme.solve(x), number=number, repeat=repeat)) / number


def time_all(problem: Problem, schemes: list[Scheme], h: float, **kwargs) -> dict[str, float]:
    """Время расчёта каждой схемы на сетке с шагом h, с."""
    x = make_grid(problem, h)
    return {s.name(): run_time(s, x, **kwargs) for s in schemes}

def convergence(problem: Problem, schemes: list[Scheme], steps: list[float]) -> dict[str, list[float]]:
    """Максимальная ошибка каждой схемы для каждого шага из steps."""
    errors: dict[str, list[float]] = {s.name(): [] for s in schemes}
    for h in steps:
        x, y_exact, solutions = solve_all(problem, schemes, h)
        for name, y in solutions:
            errors[name].append(max_error(y, y_exact))
    return errors

# ------------------------------------------
# Правило Рунге: сравнение решений на вложенных сетках.
# Нужно там, где точного решения нет (нелинейное y'' + A*|y'|*y' = b).
# Для схемы порядка p:  y_{h/r} - y  ≈  (y_{h/r} - y_h) / (r^p - 1).
# ------------------------------------------

def _refinement_ratio(h_coarse: float, h_fine: float) -> int:
    """Во сколько раз измельчён шаг; сетки должны быть вложенными (целое отношение)."""
    r = round(h_coarse / h_fine)
    if r < 2 or abs(h_coarse / h_fine - r) > 1e-9:
        raise ValueError(f"Шаги {h_coarse} и {h_fine} не дают вложенных сеток: отношение должно быть целым ≥ 2")
    return r


@dataclass(frozen=True)
class RungePair:
    """Сравнение решений одной схемы на шагах h и h/r."""
    h: float               # крупный шаг
    r: int                 # во сколько раз мельче второй шаг
    x: np.ndarray          # общие узлы (узлы крупной сетки)
    diff: np.ndarray       # y_{h/r}(x_i) - y_h(x_i) на общих узлах

    @property
    def h_fine(self) -> float:
        return self.h / self.r

    @property
    def max_diff(self) -> float:
        """Δ = max_i |y_{h/r}(x_i) - y_h(x_i)|."""
        return float(np.max(np.abs(self.diff)))

    def runge_error(self, p: float) -> float:
        """Оценка по Рунге погрешности решения на мелкой сетке h/r для схемы порядка p."""
        return self.max_diff / (self.r**p - 1)


def runge_pairs(problem: Problem, schemes: list[Scheme], steps: list[float]) -> dict[str, list[RungePair]]:
    """Для каждой схемы — сравнения решений на соседних шагах steps[k] и steps[k+1]."""
    solutions = [solve_all_schemes(problem, schemes, h) for h in steps]
    pairs: dict[str, list[RungePair]] = {s.name(): [] for s in schemes}
    for (h, (x, coarse)), (h_fine, (_, fine)) in zip(zip(steps, solutions), zip(steps[1:], solutions[1:])):
        r = _refinement_ratio(h, h_fine)
        for (name, y), (_, y_fine) in zip(coarse, fine):
            pairs[name].append(RungePair(h=h, r=r, x=x, diff=y_fine[::r] - y))
    return pairs


def observed_orders(pairs: list[RungePair]) -> list[float]:
    """Наблюдаемый порядок p_k = log_r(Δ_k / Δ_{k+1}) по трём соседним сеткам."""
    return [
        float(np.log(prev.max_diff / cur.max_diff) / np.log(prev.r))
        for prev, cur in zip(pairs, pairs[1:])
    ]


_PROBLEM_LATEX = {"a": "a", "b": "b", "y0": "y_0", "v0": "v_0", "x0": "x_0", "x_end": r"x_{\text{end}}", "A": "A"}


def problem_markdown(problem: Problem) -> str:
    """Строка с константами задачи в LaTeX: 'Параметры задачи: $a = 2$, $b = 1$, ...'."""
    return "Параметры задачи: " + ", ".join(
        f"${_PROBLEM_LATEX.get(f.name, f.name)} = {getattr(problem, f.name):g}$" for f in fields(problem)
    )


def runge_markdown(problem: Problem, schemes: list[Scheme], steps: list[float], p: float = 1) -> str:
    """Таблица оценки погрешности по Рунге в Markdown с формулами LaTeX, для display(Markdown(...)).

    Строка k: расхождение Δ между шагами h_k и h_{k+1}, наблюдаемый порядок
    (по шагам h_{k-1}, h_k, h_{k+1}) и оценка погрешности решения с шагом h_{k+1}."""
    all_pairs = runge_pairs(problem, schemes, steps)
    header = "| $h$ | $h/r$ | " + " | ".join(
        # \lvert/\rvert вместо |, иначе Markdown порежет ячейку
        rf"{_md(name)}: $\Delta = \max_i \lvert y_{{h/r}} - y_h \rvert$ | $p_{{\text{{набл}}}}$ | $\varepsilon_{{h/r}} \approx \Delta / (r^{{{p:g}}} - 1)$"
        for name in all_pairs
    ) + " |"
    lines = [problem_markdown(problem), "", header, "|---:|---:|" + "---:|---:|---:|" * len(all_pairs)]
    orders = {name: [None, *observed_orders(pairs)] for name, pairs in all_pairs.items()}
    for k in range(len(steps) - 1):
        cells = []
        for name, pairs in all_pairs.items():
            pair, order = pairs[k], orders[name][k]
            cells.append(
                f"{pow10_latex(pair.max_diff)} | {'—' if order is None else f'{order:.3f}'} | {pow10_latex(pair.runge_error(p))}"
            )
        lines.append(f"| {steps[k]:g} | {steps[k + 1]:g} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def convergence_table(problem: Problem, schemes: list[Scheme], steps: list[float]) -> None:
    """Печатает ошибку и время расчёта каждой схемы при уменьшении шага."""
    errors = convergence(problem, schemes, steps)
    times = [time_all(problem, schemes, h) for h in steps]
    print(f"{'h':>10}" + "".join(f"{name + ': ошибка':>54}{'время, мс':>12}" for name in errors))
    for k, h in enumerate(steps):
        print(f"{h:>10g}" + "".join(f"{pow10(errors[name][k]):>54}{times[k][name] * 1e3:>12.4f}" for name in errors))


def results_markdown(y_exact: np.ndarray, solutions: list[tuple[str, np.ndarray]], times: dict[str, float]) -> str:
    """Ошибка и время каждой схемы списком Markdown с формулами LaTeX, для display(Markdown(...))."""
    return "\n".join(
        f"- {_md(name)}: ошибка {pow10_latex(max_error(y, y_exact))}, время {times[name] * 1e3:.4f} мс"
        for name, y in solutions
    )


def convergence_markdown(problem: Problem, schemes: list[Scheme], steps: list[float]) -> str:
    """Таблица сходимости в Markdown с формулами LaTeX, для display(Markdown(...))."""
    errors = convergence(problem, schemes, steps)
    times = [time_all(problem, schemes, h) for h in steps]
    lines = [
        "| $h$ | " + " | ".join(f"{_md(name)}: ошибка | время, мс" for name in errors) + " |",
        "|---:|" + "---:|---:|" * len(errors),
    ]
    for k, h in enumerate(steps):
        lines.append(f"| {h:g} | " + " | ".join(f"{pow10_latex(errors[name][k])} | {times[k][name] * 1e3:.4f}" for name in errors) + " |")
    return "\n".join(lines)


# ==========================================
# Визуализация
# Каждая функция принимает необязательный ax и возвращает его,
# чтобы графики можно было собирать в subplots и сохранять для статьи.
# ==========================================

def _get_ax(ax):
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))
    return ax


def plot_solutions(problem: Problem, h: float, x, y_exact, solutions, ax=None):
    ax = _get_ax(ax)
    ax.plot(x, y_exact, linewidth=2, label="Аналитическое решение")
    for name, y in solutions:
        ax.plot(x, y, "o--", markersize=4, label=name)

    ax.set_xlabel("x")
    ax.set_ylabel("y(x)")
    ax.set_title(rf"Решение $y'' + {problem.a}y' = {problem.b}$, шаг $h={h}$")
    ax.grid(True)
    ax.legend()
    return ax


def plot_errors(x, y_exact, solutions, ax=None):
    """|y_i - y(x_i)| вдоль сетки, логарифмическая шкала."""
    ax = _get_ax(ax)
    for name, y in solutions:
        # +EPS, чтобы точные нули не пропадали с логарифмической оси
        ax.semilogy(x, np.abs(y - y_exact) + EPS, "o-", markersize=3, label=name)
    ax.set_xlabel("x")
    ax.set_ylabel(r"$|y_i - y(x_i)|$")
    ax.set_title("Погрешность вдоль сетки")
    ax.grid(True, which="both", alpha=0.4)
    ax.legend()
    return ax


def plot_convergence(problem: Problem, schemes: list[Scheme], steps: list[float], ax=None):
    """Зависимость max-ошибки от шага h в log-log масштабе."""
    ax = _get_ax(ax)
    for name, errs in convergence(problem, schemes, steps).items():
        print(f"{name}: {errs}")
        ax.loglog(steps, errs, "o-", label=name)
    ax.set_xlabel("h")
    ax.set_ylabel(r"$\max_i |y_i - y(x_i)|$")
    ax.set_title("Сходимость")
    ax.grid(True, which="both", alpha=0.4)
    ax.legend()
    return ax


def plot_runge_differences(pairs: list[RungePair], ax=None):
    """Расхождение |y_{h/r} - y_h| вдоль сетки для каждой пары соседних шагов одной схемы."""
    ax = _get_ax(ax)
    for pair in pairs:
        # узел x0 пропускаем: там оба решения равны y0, и ноль только растягивает ось
        ax.semilogy(pair.x[1:], np.abs(pair.diff[1:]) + EPS, "o-", markersize=3,
                    label=rf"$h={pair.h:g}$ и $h/{pair.r}={pair.h_fine:g}$")
    ax.set_xlabel("x")
    ax.set_ylabel(r"$|y_{h/r}(x_i) - y_h(x_i)|$")
    ax.set_title("Расхождение решений на соседних сетках")
    ax.grid(True, which="both", alpha=0.4)
    ax.legend()
    return ax


def plot_runge_convergence(all_pairs: dict[str, list[RungePair]], ax=None):
    """Зависимость max-расхождения Δ от крупного шага h в log-log масштабе."""
    ax = _get_ax(ax)
    for name, pairs in all_pairs.items():
        ax.loglog([pr.h for pr in pairs], [pr.max_diff for pr in pairs], "o-", label=name)
    ax.set_xlabel("h")
    ax.set_ylabel(r"$\Delta = \max_i |y_{h/r}(x_i) - y_h(x_i)|$")
    ax.set_title("Сходимость по Рунге")
    ax.grid(True, which="both", alpha=0.4)
    ax.legend()
    return ax


# ==========================================
# Точка входа
# ==========================================

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Сравнение разностных схем (7) и (9) для y'' + a*y' = b")
    parser.add_argument("--a", type=float, metavar="a", default=2.0, help="коэффициент a (по умолчанию %(default)s)")
    parser.add_argument("--b", type=float, metavar="b", default=1.0, help="правая часть b (по умолчанию %(default)s)")
    parser.add_argument("--y0", type=float, metavar="y0", default=1.0, help="y(x0) (по умолчанию %(default)s)")
    parser.add_argument("--v0", type=float, metavar="v0", default=2.0, help="y'(x0) (по умолчанию %(default)s)")
    parser.add_argument("--x0", type=float, metavar="x0", default=0.0, help="левый конец отрезка (по умолчанию %(default)s)")
    parser.add_argument("--x_end", type=float, metavar="x_end", default=5.0, help="правый конец отрезка (по умолчанию %(default)s)")
    parser.add_argument("--A", type=float, metavar="A", default=0.0, help="параметр A (по умолчанию %(default)s)")
    args = parser.parse_args(argv)
    if args.x_end <= args.x0:
        parser.error("x_end должен быть больше x0")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    problem = Problem(a=args.a, b=args.b, y0=args.y0, v0=args.v0, x0=args.x0, x_end=args.x_end, A=args.A)
    h = 0.1

    SCHEMES = {Scheme9(problem)}

    x, y_exact, solutions = solve_all(problem, SCHEMES, h)
    times = time_all(problem, SCHEMES, h)

    print(f"Шаг h = {h}")
    for name, y in solutions:
        print(f"{name}: максимальная ошибка {pow10(max_error(y, y_exact))}, время {times[name] * 1e3:.4f} мс")
    print()
    convergence_table(problem, SCHEMES, [0.2, 0.1, 0.05, 0.025])

    plot_solutions(problem, h, x, y_exact, solutions)
    plt.show()


if __name__ == "__main__":
    main()
