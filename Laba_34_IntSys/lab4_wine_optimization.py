import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn import datasets
from sklearn.model_selection import (
    train_test_split,
    learning_curve,
    GridSearchCV,
    StratifiedKFold,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
from imblearn.over_sampling import SMOTE

# данные из практики №3
wine = datasets.load_wine()
X, y = wine.data, wine.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Лучшую модель взял RF
rf_baseline = RandomForestClassifier(
    n_estimators=100, class_weight="balanced", random_state=42
)
rf_baseline.fit(X_train, y_train)
y_pred_baseline = rf_baseline.predict(X_test)
report_baseline = classification_report(
    y_test, y_pred_baseline, target_names=wine.target_names, output_dict=True
)
macro_f1_baseline = report_baseline["macro avg"]["f1-score"]

print(f"  Модель: RandomForest(n_estimators=100, class_weight='balanced') (c прошлого задания)")
print(f"  Macro F1 на тесте: {macro_f1_baseline:.4f}")
print(f"\n{classification_report(y_test, y_pred_baseline, target_names=wine.target_names)}")

results_table = {
    "Базовая модель (практика 3)": macro_f1_baseline,
}

# 1: Применение продвинутых методов для дисбаланса — SMOTE
print("1: SMOTE")

# SMOTE (Synthetic Minority Over-sampling Technique) создаёт синтетические
# образцы для малочисленных классов. Алгоритм:
#   1. Для каждого объекта меньшинства находит k ближайших соседей.
#   2. Случайно выбирает одного из них.
#   3. Генерирует новую точку на отрезке между исходным объектом и соседом.
#  !SMOTE применяется ТОЛЬКО к тренировочной выборке, чтобы не допустить
# утечки синтетических данных в валидацию/тест.

# ДО применения SMOTE
unique_before, counts_before = np.unique(y_train, return_counts=True)
print("\nРаспределение классов в train ДО SMOTE:")
for cls, cnt in zip(unique_before, counts_before):
    print(f"  Класс {cls} ({wine.target_names[cls]:>10}): {cnt} объектов")

# 1.2 Применяем SMOTE к тренировочным данным
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

# ПОСЛЕ SMOTE
unique_after, counts_after = np.unique(y_train_sm, return_counts=True)
print("\nРаспределение классов в train ПОСЛЕ SMOTE:")
for cls, cnt in zip(unique_after, counts_after):
    print(f"  Класс {cls} ({wine.target_names[cls]:>10}): {cnt} объектов")

# 1.3 Обучаем RF на сбалансированных данных
# Используем те же гиперпараметры RF, что в практике №3, но уже БЕЗ
# class_weight='balanced' — балансировка теперь на SMOTE.
rf_smote = RandomForestClassifier(n_estimators=100, random_state=42)
rf_smote.fit(X_train_sm, y_train_sm)

y_pred_smote = rf_smote.predict(X_test)
report_smote = classification_report(
    y_test, y_pred_smote, target_names=wine.target_names, output_dict=True
)
macro_f1_smote = report_smote["macro avg"]["f1-score"]

print(f"\n RF + SMOTE — Classification Report:")
print(classification_report(y_test, y_pred_smote, target_names=wine.target_names))
print(f"  Macro F1:  базовая = {macro_f1_baseline:.4f}  ->  RF+SMOTE = {macro_f1_smote:.4f} ")

# Выбираем лучшую модель для следующего раздела
# Поскольку опять модели одинаково хороши,то я просто выберу RF с применением SMOTE

best_model_so_far = rf_smote
best_X_train = X_train_sm
best_y_train = y_train_sm
best_label = "RF + SMOTE"
best_macro_f1 = macro_f1_smote
results_table["+ SMOTE"] = macro_f1_smote
print(f"\n  Модель для дальнейшего анализа: {best_label} ")


#2: Диагностика модели с помощью кривых обучения
print("2: КРИВЫЕ ОБУЧЕНИЯ (LEARNING CURVES)")

# learning_curve строит зависимость метрики (accuracy) от размера тренировочной выборки:
#    - train score  — оценивается на том подмножестве, на котором обучалась модель.
#    - val score    — оценивается на оставшихся данных (кросс-валидация).
# По форме кривых делаем диагноз:
#    - Переобучение (overfitting): train >> val, большой зазор между кривыми.
#    - Недообучение (underfitting): обе кривые низкие и почти не растут.
#    - Хорошая модель: кривые сходятся, val растёт при увеличении данных.

# Используем StratifiedKFold, чтобы в каждом фолде сохранялись пропорции классов
# n_splits=5 – данные будут разбиты на 5 фолдов, на каждой итерации 4 фолда для обучения, 1 для валидации.
# shuffle=True – перед разбиением данные перемешиваются
cv_lc = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# train_sizes — доли от тренировочного набора, при которых строим точки кривой
train_sizes = np.linspace(0.1, 1.0, 10)  # от 10% до 100% данных, 10 точек
# Cоздаёт массив из 10 равномерно распределённых чисел от 0.1 до 1.0.
# Это относительные доли от обучающей выборки, при
# которых будет измеряться качество: 10%, 20%, ..., 100%.


# learning_curve для каждого знач. из train_sizes несколько раз по числу фолдов случайно выбирает
# подмножество обуч. данных указанного размера(10% ит.д.). Затем обучаеь модель RF+SMOTE на этом
# подмножетсве и уже оценивает качество на том же train score и на валидационной части фолда (validation score)

# learning_curve возвращает:
#   train_sizes_abs  — абсолютное число объектов в каждой доле train_sizes
#   train_scores     — матрица [n_splits × n_points] оценок на train
#   val_scores       — матрица [n_splits × n_points] оценок на validation
train_sizes_abs, train_scores, val_scores = learning_curve(
    estimator=best_model_so_far,
    X=best_X_train,
    y=best_y_train,
    cv=cv_lc,
    train_sizes=train_sizes,
    scoring="f1_macro",   # Оптимизируем ту же метрику, что в задании
    n_jobs=-1,            # Параллельное выполнение на всех ядрах
)

# Усредняем по фолдам и считаем стандартное отклонение (для доверительной полосы)
train_mean = train_scores.mean(axis=1)
train_std  = train_scores.std(axis=1)
val_mean   = val_scores.mean(axis=1)
val_std    = val_scores.std(axis=1)

# Построение графика
fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(train_sizes_abs, train_mean, "o-", color="#4C72B0",
        label="Train macro-F1", linewidth=2)
# fill_between рисует доверительный коридор ±std вокруг средней кривой
ax.fill_between(train_sizes_abs,
                train_mean - train_std,
                train_mean + train_std,
                alpha=0.15, color="#4C72B0")

ax.plot(train_sizes_abs, val_mean, "s--", color="#DD8452",
        label="Validation macro-F1", linewidth=2)
ax.fill_between(train_sizes_abs,
                val_mean - val_std,
                val_mean + val_std,
                alpha=0.15, color="#DD8452")

ax.set_xlabel("Размер тренировочной выборки (объектов)")
ax.set_ylabel("Macro F1-score")
ax.set_title(f"Кривые обучения: {best_label}", fontweight="bold")
ax.legend(loc="lower right")
ax.set_ylim(0.5, 1.05)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("learning_curves.png", dpi=150, bbox_inches="tight")
plt.show()

print("""
    По графику:
    1. Признаки переобучения есть,но они слабые. Кривая train = 1.0 почти на всем диапазоне,
    кривая validation чуть ниже train и разрыв между кривыми небольшой,но он есть.
    2.Модель почти дообучена,тк в начале validation кривая растет быстро,
    потом выхожит на "плато". Но модель может еще "выйграть" от увеличения данных.
    Однако опять же train кривая почти всегда = 1.0,что может говорить о небольшом переобучении.
    3. Как можно улучшить модель:
    - Как уже выяснилось - добавить больше данных.
    - Можно попробовать упросить модель и ограничить глубину деревьев (max_depth) 
      или увеличить мин. число объектов в листе (min_samples_leaf).
    - Провести подбор гиперпараметров с помощью GridSearchCV.
""")

# Диагностика
final_gap  = train_mean[-1] - val_mean[-1]   # Зазор в последней точке (100% данных)
val_growth = val_mean[-1] - val_mean[0]      # Прирост val-кривой от 10% до 100%

print(f"\n  Диагностика кривых обучения:")
print(f"    Train F1  100% данных: {train_mean[-1]:.4f}")
print(f"    Val   F1  100% данных: {val_mean[-1]:.4f}")
print(f"    Зазор (train - val):      {final_gap:.4f}")
print(f"    Прирост val от 10 -> 100%:   {val_growth:.4f}")

print("""
    Train F1 у нас = 1.0,что говорит о том,что модель запомнила обуч.выборку
    Validation = 0.9806 - модель хорошо работает на новых данныъх
    Зазор  (Gap)= 0.0194(2%) ,что говорит о легком переобучении
    Прирост(Growth) validation = 0.1142(11%) - модель выйгрывает от увеличения данных(тоесть
    когда было мало данных,то качество было 0.87, а когда стало больше,то 0.98)
""")


# 3: Комплексная настройка — Pipeline + GridSearchCV
print("3: PIPELINE + GRIDSEARCHCV")

# 3.1 Создаём Pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),          # Шаг 1: нормализация признаков
    ("clf", RandomForestClassifier(        # Шаг 2: классификатор
        random_state=42,
        class_weight="balanced",           # Сохраняем настройку из практики №3
    )),
])

# 3.2 Сетка гиперпараметров
# Названия параметров в Pipeline строятся как "имя_шага__параметр_модели"
param_grid = {
    "clf__n_estimators": [50, 100],        # Количество деревьев в ансамбле
    "clf__max_depth":    [5, 10, None],    # максимальная глубина дерева
    "clf__min_samples_split": [2, 5],      # Мин. кол-во объектов для разбиения узла
}

# 3.3 StratifiedKFold — стратифицированная кросс-валидация
# k=3 означает разбиение train на 3 фолда; на каждой итерации:
#   - 2 фолда используются для обучения,
#   - 1 фолд — для оценки метрики.
# stratify гарантирует, что в каждом фолде пропорции классов сохранены.
cv_gs = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

# 3.4 GridSearchCV перебирает все комбинации param_grid
# refit=True — после поиска автоматически переобучает лучшую конфигурацию
# на всём train-наборе.
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=cv_gs,
    scoring="f1_macro",   # целевая метрика оптимизации
    n_jobs=-1,            # параллельный перебор на всех ядрах
    refit=True,           # ппереобучаем лучшую модель на всём train
    verbose=0,            # не выводить промежуточные сообщения
)

# Обучаем на тренировочных данных с SMOTE (если он дал прирост) или оригинальных
grid_search.fit(best_X_train, best_y_train)

# 3.5 Результаты GridSearch
best_params  = grid_search.best_params_
best_cv_f1   = grid_search.best_score_

# Оцениваем лучшую модель(RandomForest) на тестовой выборке
# best_estimator_ — это уже переобученный на всём train pipeline
y_pred_gs = grid_search.best_estimator_.predict(X_test)
report_gs  = classification_report(
    y_test, y_pred_gs, target_names=wine.target_names, output_dict=True
)
macro_f1_gs = report_gs["macro avg"]["f1-score"]

print(f"\n  Оценка на TEST:")
print(classification_report(y_test, y_pred_gs, target_names=wine.target_names))
print(f"  Итоговый Macro F1 на тесте: {macro_f1_gs:.4f}")

results_table["+ GridSearchCV"] = macro_f1_gs

# ИТОГОВАЯ СРАВНИТЕЛЬНАЯ ТАБЛИЦА

print("\n" + "-" * 70)
print("ИТОГОВАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ")

print(f"\n{'Шаг':<40} {'Macro F1 (test)':>15} ")
print("-" * 60)
baseline_val = list(results_table.values())[0]

for step, f1 in results_table.items():
    print(f"  {step:<38} {f1:>15.4f} ")

print("-" * 60)

# ИТОГ
print("\n" + "-" * 70)
print("ИТОГ")
print(f"""
   Посколько у модели на данном датасете и так на базовой модели macro F1 был 1.0 ,
   то и по следующим шагам она уже лучше бы и не стала. Однако все шаги были проделаны и 
   модель не ухудшилась.
""")
