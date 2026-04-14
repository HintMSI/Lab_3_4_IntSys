import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay,
)
from sklearn.preprocessing import StandardScaler

# 1: Исследование данных и подготовка
print("1: ИССЛЕДОВАНИЕ ДАННЫХ И ПОДГОТОВКА")

# 1.1 Загрузка датасета
wine = datasets.load_wine()
X = wine.data
y = wine.target

print(f"\n Количество классов: {len(wine.target_names)}")
print(f"   Названия классов: {list(wine.target_names)}")
print(f"\n Количество признаков: {X.shape[1]}")
print(f"   Признаки: {list(wine.feature_names)}")

# 1.2 Базовый EDA — распределение классов
print("\n Распределение классов:")
unique, counts = np.unique(y, return_counts=True)
for cls, cnt in zip(unique, counts):
    pct = cnt / len(y) * 100
    print(f"   Класс {cls} ({wine.target_names[cls]:>10}): {cnt} объектов ({pct:.1f}%) ")


# 1.3 Разделение на train/test со стратификацией(сохранением пропорций классов в train,test как и в y)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Масштабирование (нужно для LogisticRegression)
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

# 2: Обучение и базовая оценка
print("2: ОБУЧЕНИЕ И БАЗОВАЯ ОЦЕНКА")

# 2.1 Обучение моделей
rf_model = RandomForestClassifier(n_estimators=100, random_state=42) # n_estimators - кол-во деревьев
rf_model.fit(X_train, y_train)

lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train_sc, y_train)

models = {
    "RandomForest": (rf_model, X_test, y_test),
    "LogisticRegression": (lr_model, X_test_sc, y_test),
}

# 2.2 Оценка каждой модели
results = {}
fig_cm, axes_cm = plt.subplots(1, 2, figsize=(13, 5))
fig_cm.suptitle("Матрицы ошибок", fontsize=14, fontweight="bold")

for ax, (name, (model, X_t, y_t)) in zip(axes_cm, models.items()):
    y_pred = model.predict(X_t)
    acc = accuracy_score(y_t, y_pred)
    report = classification_report(y_t, y_pred, target_names=wine.target_names, output_dict=True)

    results[name] = {"accuracy": acc, "report": report, "y_pred": y_pred}

    print(f"  Модель: {name}")
    print(f"  Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    print(f"\n  Classification Report:")
    print(classification_report(y_t, y_pred, target_names=wine.target_names))

    # Матрица ошибок
    ConfusionMatrixDisplay.from_predictions(
        y_t, y_pred,
        display_labels=wine.target_names,
        ax=ax,
        colorbar=False,
        cmap="Blues",
    )
    ax.set_title(f"{name}\nAccuracy: {acc:.4f}", fontsize=12)

plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.show()


# 2.3 Анализ худшего класса
print("Какой класс предсказывается хуже всего?")

print(f"Поскольку обе модели имеют RECALL по каждому классу 1.00, "
      f"\nто следовательно каждый класс предсказывается одинаково и идеально")
print(f"И по матрице ошибок можно понять,что модели достигли идеальной классификации "
      f"\nи кол-во FP и FN результатов равно 0")
print("\n ")

#  3: Сравнение и выбор стратегии
print(" 3: СРАВНЕНИЕ И ВЫБОР СТРАТЕГИИ")

# 3.1 Сравнение macro-F1
print("\n Сравнение макро-усредненного F1-score (macro avg F1):")
for name, res in results.items():
    macro_f1 = res["report"]["macro avg"]["f1-score"]
    print(f"   {name:25s}: macro F1 = {macro_f1:.4f}")


print(f"Тк у обоих моделей одинаковый macro F1,"
      f"\nто обе модели получаются одинаково справляются с балансом между классами")
print("\n")

# 3.2 RandomForest с class_weight='balanced'
rf_balanced = RandomForestClassifier(
    n_estimators=100, random_state=42, class_weight="balanced"
)
rf_balanced.fit(X_train, y_train)
y_pred_bal = rf_balanced.predict(X_test)

report_bal = classification_report(
    y_test, y_pred_bal, target_names=wine.target_names, output_dict=True
)
acc_bal = accuracy_score(y_test, y_pred_bal)


print("  RandomForest с class_weight='balanced'")
print(f"  Accuracy: {acc_bal:.4f}")
print(classification_report(y_test, y_pred_bal, target_names=wine.target_names))

# Сравнение recall для худшего класса до и после
print("  Сравнение recall по классам (RF базовый → RF balanced):")
for cls in wine.target_names:
    r_base = results["RandomForest"]["report"][cls]["recall"]
    r_bal = report_bal[cls]["recall"]
    print(f"   {cls:>12}: {r_base:.2f} → {r_bal:.2f}")

macro_f1_bal = report_bal["macro avg"]["f1-score"]
macro_f1_base = results["RandomForest"]["report"]["macro avg"]["f1-score"]
print(f"\n   Macro F1: {macro_f1_base:.4f} → {macro_f1_bal:.4f}  ")

print("\nПоскольку модель в данном случае была и так идеальная,"
      "\nто параметр class_weight=’balanced’ в RF никак не повлиял на метрики recall и marcro F1. "
      "\nДа и классы у нас одинаково идеальные.")

# ИТОГОВЫЙ ВЫВОД
print("\n" + "-" * 70)
print("ИТОГОВЫЙ ВЫВОД")
print("""
1. В данном случае сложно рассуждать какую модель брать для итогово прототипа,тк 
   обе модели показали одинаково иделаьный результат на этом датасете,однако 
   я бы выбрал RandomForest,тк в отличии от LogisticRegression он не требует масштабирования.

2. Про настройки:
   Если важно не пропускать редкий класс я бы лучше выбрал модель RandomForest:
    RandomForestClassifier(class_weight='balanced', n_estimators=100) 
    (Если же мы будем для дисбаланса классов юзать SMOTE,то он обычно игнорирует редкие классы) 
   Причины(По метрикам в данном датасете сравнивать нет смысла,поэтому описал общие причины):
   - Устойчив к выбросам и не требует масштабирования.
   - class_weight='balanced' целенаправленно снижает пропуски редких
     объектов (повышает recall).
   - Интерпретируемость через feature importances(тоесть поможет понять какие признаки повлияли на итог).
""")
