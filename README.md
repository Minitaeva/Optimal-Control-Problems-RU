# Исходный код из книги «Задачи оптимального управления: теория, вычисления и приложения в динамических системах. Современные подходы, параллельные вычисления и примеры моделей на C#, Python, Julia и Engee»

[English repository](https://github.com/Minitaeva/Optimal-Control-Problems)

[![DOI 10.5281/zenodo.24557936](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24557936-007ec6?style=flat-square)](https://doi.org/10.5281/zenodo.24557936)
[![Последний релиз](https://img.shields.io/github/v/release/Minitaeva/Optimal-Control-Problems-RU?style=flat-square&color=6f42c1)](https://github.com/Minitaeva/Optimal-Control-Problems-RU/releases/latest)
[![Лицензия MIT](https://img.shields.io/github/license/Minitaeva/Optimal-Control-Problems-RU?style=flat-square&color=22863a)](LICENSE)

Здесь собран исходный код глав 2–10 с русскими комментариями и русскоязычные README разделов. В тексте книги даны листинги из [англоязычного оригинала](https://github.com/Minitaeva/Optimal-Control-Problems). В подписи к каждому листингу указан относительный путь к исходному файлу. Структура каталогов совпадает в обоих репозиториях.

## Структура

```
./
  ch02_indirect/           # глава → раздел → платформа
    sec2_1_brachistochrone/{csharp,python,julia,engee}/
    sec2_2_zermelo/{csharp,python,julia}/
    sec2_3_goddard/{csharp,python,julia}/
    sec2_4_numerics/{csharp,python,julia}/
  ch03_dp/                 # sec3_1_pendulum, sec3_2_diffrobot, sec3_3_cstr, sec3_4_scaling (все 4 платформы)
  ch04_lqr/                # sec4_1_cartpole, sec4_2_lqg, sec4_3_satellite, sec4_4_extensions (все 4)
  ch05_direct/             # sec5_1_cartpole, sec5_2_goddard_cstr, sec5_3_ip_newton, sec5_4_identification (все 4)
  ch06_mpc/                # sec6_1_cstr, sec6_2_cartpole, sec6_3_timing, sec6_4_realtime_arch (все 4)
  ch07_robust/             # sec7_1_scenarios, sec7_2_tube_mpc, sec7_3_merton_ramsey (все 4)
  ch08_adp_rl/             # sec8_1_fvi, sec8_2_actor_critic, sec8_3_transfer (все 4)
  ch09_cbo/                # sec9_1_benchmarks, sec9_2_goddard_params, sec9_3_stats (все 4)
  ch10_clc/                # sec10_1_identification, sec10_2_optimal_control, sec10_3_engee_verification, sec10_4_cstr (все 4, включая C#)
```

Папка `engee/` может содержать скрипты `.ngscript`, файлы моделей `.engee` или описания блочных моделей со снимком схемы и скриптом настройки. Для примеров из Engee Community приводится ссылка на проект в каталоге и, где применимо, локальный скрипт восстановления.

## Конвенции

1. **Один раздел = одна модель.** Параметры модели — в общем модуле (`model_*.py` / `Model*.cs` / `model_*.jl`), чтобы реализации платформ трактовали задачу идентично.
2. **Эталонные значения.** Каждый расчёт выводит итоговое J (и траекторию в CSV в `results/` внутри раздела) — они сверяются между платформами (допуск указан в главе).
3. **Детерминизм.** Все seed фиксированы константами в коде; параллельные редукции — с явным порядком агрегации.
4. **Параллелизм.** В каждом разделе обязательны: последовательная версия, параллельная версия и замер speedup (число потоков 1/2/4/8) с сохранением результата в `results/speedup_*.csv`. Инструменты: C# — `Parallel.For`/`Task`; Python — `multiprocessing` (numpy-потоки — где уместно); Julia — `Threads.@threads`/`ThreadsX`; Engee — многопоточный Julia, GPU для нейросетей.
5. **Листинги.** Книжный листинг = срез файла репозитория, не перепечатка: заголовок файла несёт ссылку на раздел (в формате «гл. 9 сек. 9.1»), подпись листинга в книге называет файл, а приложение D книги сопоставляет номер каждого листинга его файлу. Если Julia-файл раздела сам печатается в книге, заголовочная ячейка Engee-ноутбука цитирует номер книжного листинга (`# Листинг 9.2 — …`; в английском дереве — `# Listing 9.2 — …`).
6. **Зависимости.** Примеры на C# используют собственные численные процедуры без внешних пакетов NuGet. В Python используются NumPy, SciPy и Matplotlib, а в главах 8 и 10 также PyTorch. Пакеты Julia перечислены в приложении A. Примеры Engee используют локальные скрипты и скрипты из Community.
7. **Двуязычное зеркало.** При изменении кода сохраняйте одинаковую структуру и поведение английской и русской версий.

## Карта «глава ↔ раздел ↔ папка»

В приложении D книги приведено соответствие номеров листингов файлам репозитория.

## Оглавление README секций

<!-- README-TOC-START -->
Оглавление README секций (русская версия):

**Глава 2 — Косвенные методы**

- [sec2_1_brachistochrone — защищённый метод стрельбы на брахистохроне](ch02_indirect/sec2_1_brachistochrone/README.md)
- [sec2_2_zermelo — навигация Цермело: bang–bang с сингулярным круизным участком](ch02_indirect/sec2_2_zermelo/README.md)
- [sec2_3_goddard — восхождение Годдарда косвенным методом стрельбы](ch02_indirect/sec2_3_goddard/README.md)
- [sec2_4_numerics — интеграторы за невязками стрельбы: фиксированный и адаптивный шаг](ch02_indirect/sec2_4_numerics/README.md)

**Глава 3 — Динамическое программирование на сетках**

- [Динамическое программирование для маятника (конечный горизонт)](ch03_dp/sec3_1_pendulum/README.md)
- [Дифференциальный робот на конечном графе](ch03_dp/sec3_2_diffrobot/README.md)
- [Реактор CSTR на конечном горизонте](ch03_dp/sec3_3_cstr/README.md)
- [Масштабирование периодических проходов Беллмана](ch03_dp/sec3_4_scaling/README.md)

**Глава 4 — Линейно-квадратичное регулирование**

- [Секция 4.1 — LQR-стабилизация карт-маятника (дискретный LQR, ZOH)](ch04_lqr/sec4_1_cartpole/README.md)
- [Секция 4.2 — LQG: фильтр Калмана, EKF, стохастический замкнутый контур](ch04_lqr/sec4_2_lqg/README.md)
- [Секция 4.3 — Спутник: LQR ориентации (основной) + стабилизация орбиты Клохесси–Уилтшира (разобранный пример)](ch04_lqr/sec4_3_satellite/README.md)
- [sec4_4_extensions — расширения LQR для маятника на тележке](ch04_lqr/sec4_4_extensions/README.md)

**Глава 5 — Прямые методы**

- [sec5_1 — Переворот маятника на тележке прямой коллокацией](ch05_direct/sec5_1_cartpole/README.md)
- [sec5_2_goddard_cstr — ограничения состояния в NLP (Goddard + CSTR)](ch05_direct/sec5_2_goddard_cstr/README.md)
- [sec5_3 — Сам IP-Ньютон движок: валидация, центральный путь, разреженность](ch05_direct/sec5_3_ip_newton/README.md)
- [sec5_4_identification — идентификация параметров маятника как NLP (Gauss-Newton IPM)](ch05_direct/sec5_4_identification/README.md)

**Глава 6 — Оптимальное управление в реальном времени и MPC**

- [sec6_1_cstr — нелинейное MPC реактора](ch06_mpc/sec6_1_cstr/README.md)
- [sec6_2_cartpole — ограниченное линейное MPC как квадратичная программа](ch06_mpc/sec6_2_cartpole/README.md)
- [sec6_3_timing — сколько стоит один шаг MPC (бюджет реального времени)](ch06_mpc/sec6_3_timing/README.md)
- [sec6_4_realtime_arch — архитектура контура реального времени](ch06_mpc/sec6_4_realtime_arch/README.md)

**Глава 7 — Робастное и стохастическое управление**

- [sec7_1_scenarios — сценарная оптимизация реактора](ch07_robust/sec7_1_scenarios/README.md)
- [sec7_2_tube_mpc — трубное MPC: номинальный контур плюс обратная связь по ошибке](ch07_robust/sec7_2_tube_mpc/README.md)
- [sec7_3_merton_ramsey — портфель Мёртона и модель роста Рамсея](ch07_robust/sec7_3_merton_ramsey/README.md)

**Глава 8 — Обучение в управлении: ADP и RL**

- [sec8_1_fvi — подогнанная итерация по значению для маятника](ch08_adp_rl/sec8_1_fvi/README.md)
- [sec8_2_actor_critic — имитация, затем тонкая настройка actor-critic](ch08_adp_rl/sec8_2_actor_critic/README.md)
- [sec8_3_transfer — перенос политики и суррогатная модель динамики](ch08_adp_rl/sec8_3_transfer/README.md)

**Глава 9 — Консенсусная оптимизация**

- [Секция 9.1 — CBO на бенчмарках Растригина и Эккли](ch09_cbo/sec9_1_benchmarks/README.md)
- [Секция 9.2 — CBO на полиномиальной параметризации тяги Goddard](ch09_cbo/sec9_2_goddard_params/README.md)
- [Секция 9.3 — Статистика успехов (M = 100 прогонов, 5-D бенчмарки)](ch09_cbo/sec9_3_stats/README.md)

**Глава 10 — Совмещённое обучение и управление**

- [sec10_1_identification — гибридная модель робота через дообучение остатка](ch10_clc/sec10_1_identification/README.md)
- [sec10_2_optimal_control — минимально-временное планирование на гибридной модели](ch10_clc/sec10_2_optimal_control/README.md)
- [sec10_3_engee_verification — верификация гибридного замкнутого контура в Engee](ch10_clc/sec10_3_engee_verification/README.md)
- [sec10_4_cstr — конвейер ОУ-ОС для РПС](ch10_clc/sec10_4_cstr/README.md)
<!-- README-TOC-END -->
