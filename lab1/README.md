# Лабораторна робота 1. Алгоритм Шора (Qiskit), варіант 3

Дослідження квантової схеми алгоритму Шора та її оптимізацій: $N = 143$, основи $a \in \{10, 3, 4\}$.
Звіт (LaTeX) лежить у каталозі `LaTeX/`, код - у `code/`.

## Структура каталогів

```
lab1/
├── code/                    модулі та скрипти
│   ├── number_theory.py     modpow, ланцюгові дроби, відновлення порядку, крок gcd
│   ├── oracles.py           оператор C-U_c: таблиця перестановки, щільна матриця, синтез мережі MCX, перевірки
│   ├── qft.py               власне QFT / AQFT (k_max) і обернене
│   ├── shor_circuits.py     стандартна схема (3n кубітів) і напівкласична (n + 1 кубіт)
│   ├── postprocess.py       обробка вимірювань, повний рандомізований алгоритм Шора
│   ├── simulation.py        запуск на AerSimulator (SamplerV2, точні ймовірності, вектор стану), шляхи
│   ├── resources.py         кубіти, вентилі, CX, глибина на логічному рівні і в базисі {cx, rz, sx, x}
│   ├── variant.py           дані варіанта 3, малий приклад N = 21, напівпрості числа для завдання 3
│   ├── tex.py               генерація LaTeX-таблиць і макросів зі значеннями
│   ├── plotstyle.py         спільний стиль графіків
│   ├── task1.py             завдання 1 (б, в)
│   ├── task2.py             завдання 2 (а, б, в)
│   ├── task3_scaling.py     завдання 3: вимірювання часу й пам'яті
│   └── task3_plot.py        завдання 3: графіки, таблиця, значення
├── results/                 CSV/JSON/NPY з результатами (не в git, створюється скриптами)
├── LaTeX/                   Report_lab1.tex, source_lab.tex, references.bib,
│                            згенеровані tab_*.tex, task*_values.tex, figures/
├── requirements.txt
└── README.md
```

## Вимоги

* Python 3.10+ (перевірено на 3.12);
* пакети з `requirements.txt`: Qiskit 2.6.3, qiskit-aer 0.18.4, NumPy, Matplotlib, psutil, pylatexenc;
* для звіту: TeX Live з `lualatex` і `biber`.

## Встановлення

Linux / macOS, з каталогу `lab1`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Запуск

Усі команди виконуються з каталогу `lab1` в активованому середовищі. Скрипти перезаписують таблиці й рисунки
в `LaTeX/`, тож після них досить перекомпілювати звіт.

| Команда | Що робить | Час (Apple M1 Pro) |
|---|---|---|
| `python code/task1.py --part b` | 1б: п'ять станів для N = 21, a = 2, перевірка формул, ланцюгові дроби | секунди |
| `python code/task1.py --part c` | 1в: N = 143, a = 10, 3, 4 на 24 кубітах, 8192 постріли | ~6 хв |
| `python code/task2.py` | 2б: AQFT, k_max = 0..15; 2а: напівкласична схема; 2в: таблиця ресурсів | ~10 хв |
| `python code/task3_scaling.py --mode standard --label m1pro` | 3: стандартна схема, n = 4, 5, ... до межі | ~10-25 хв |
| `python code/task3_scaling.py --mode semiclassical --label m1pro` | 3: напівкласична схема, щільні матриці | хвилини |
| `python code/task3_scaling.py --mode semiclassical-mcx --label m1pro` | 3: напівкласична схема, мережі MCX | ~20-40 хв |
| `python code/task3_plot.py --label m1pro` | графіки, таблиця та значення для завдання 3 | секунди |

Генератори випадкових чисел і симулятор використовують фіксоване зерно `SEED = 2026`, тому повторний запуск дає
ті самі числа (крім вимірювань часу). `task2.py --part a` і `--part c` використовують результати `--part b`.

Щодо завдання 3:

* кожне N факторизується в окремому процесі (чисте вимірювання пікової пам'яті через `getrusage`);
* для однакового зерна всі три режими пробують ту саму послідовність основ a;
* вимірювання зупиняються після першого запуску, довшого за 600 с (`--soft-limit`), запуск, довший за 900 с
  (`--hard-limit`), примусово переривається, а N не запускається, якщо оцінка пам'яті перевищує 60 % ОЗП.

## Звіт

```bash
cd LaTeX
lualatex Report_lab1 && biber Report_lab1 && lualatex Report_lab1 && lualatex Report_lab1
```

Преамбула `../../packages.tex` використовує шрифти Bookman Old Style, Tahoma і Comic Mono.

## Власний і бібліотечний код

* **Власний:** класична частина (швидке піднесення до степеня, ланцюгові дроби, відновлення порядку через НСК
  знаменників, крок gcd), таблиця перестановки та щільна матриця керованого модульного множення, синтез мережі MCX
  методом перетворень (Miller-Maslov-Dueck) і перевірка обох форм на всіх базисних станах, QFT/AQFT, генератори
  стандартної та напівкласичної схем лише за (N, a), формули п'яти проміжних станів, метрики P1/P2, підрахунок
  ресурсів, усі сценарії експериментів, таблиці та графіки.
* **Бібліотечний:** `QuantumCircuit` і стандартні вентилі, `if_test`, `UnitaryGate` (контейнер для нашої матриці),
  `transpile`, `AerSimulator`, `SamplerV2`, `save_probabilities` / `save_statevector`, `SetStatevector`;
  `Operator` і `QFTGate` лише для перевірок.
